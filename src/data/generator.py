"""Synthetic HR dataset generator with drift simulation.

Creates a realistic turnover-prediction training dataset and then
generates 3 months of production data with progressive drift patterns:
- Month 1: stable (no drift)
- Month 2: moderate data drift (distribution shifts)
- Month 3: severe drift + schema issues + missing values

Usage
-----
    python -m src.data.generator
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker
from loguru import logger

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

DEPARTMENTS = [
    "Engineering", "Data Science", "Product", "Design",
    "Finance", "Human Resources", "Marketing", "Sales",
    "Operations", "Legal",
]

GENDERS = ["M", "F", "NB"]
GENDER_WEIGHTS = [0.48, 0.48, 0.04]

EDUCATION_LEVELS = ["High School", "Bachelor", "Master", "PhD"]
EDUCATION_WEIGHTS = [0.15, 0.45, 0.30, 0.10]

# Expected schema for validation
FEATURE_SCHEMA: dict[str, str] = {
    "employee_id": "int64",
    "age": "int64",
    "gender": "object",
    "department": "object",
    "education_level": "object",
    "tenure_years": "float64",
    "monthly_salary": "float64",
    "satisfaction_score": "float64",
    "performance_rating": "float64",
    "overtime_hours_monthly": "float64",
    "distance_from_home_km": "float64",
    "num_projects": "int64",
    "last_promotion_years": "float64",
    "training_hours_yearly": "float64",
    "work_life_balance": "int64",
    "manager_rating": "float64",
}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class HRDataGenerator:
    """Generate synthetic HR turnover data with optional drift."""

    def __init__(self, n_employees: int = 2000, seed: int = 42) -> None:
        self.n_employees = n_employees
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.fake = Faker("pt_BR")
        self.fake.seed_instance(seed)

    def generate_training_data(self) -> pd.DataFrame:
        """Generate baseline training dataset (stable distribution)."""
        logger.info("Generating training data: {} employees", self.n_employees)
        return self._generate_batch(
            n=self.n_employees,
            drift_factor=0.0,
            inject_missing=False,
            inject_schema_errors=False,
            label="training",
        )

    def generate_production_month(
        self,
        month: int,
        n: int | None = None,
    ) -> pd.DataFrame:
        """Generate one month of production data with optional drift.

        Parameters
        ----------
        month : int
            Month number (1 = stable, 2 = moderate drift, 3 = severe drift).
        n : int, optional
            Number of rows. Defaults to ~1/12 of training size.
        """
        n = n or max(100, self.n_employees // 12)

        drift_configs: dict[int, dict[str, Any]] = {
            1: {
                "drift_factor": 0.0,
                "inject_missing": False,
                "inject_schema_errors": False,
            },
            2: {
                "drift_factor": 0.4,
                "inject_missing": True,
                "inject_schema_errors": False,
            },
            3: {
                "drift_factor": 0.8,
                "inject_missing": True,
                "inject_schema_errors": True,
            },
        }

        config = drift_configs.get(month, drift_configs[3])
        logger.info(
            "Generating production month {}: n={}, drift={:.1f}",
            month, n, config["drift_factor"],
        )

        return self._generate_batch(
            n=n,
            label=f"production_month_{month}",
            **config,
        )

    def _generate_batch(
        self,
        n: int,
        drift_factor: float = 0.0,
        inject_missing: bool = False,
        inject_schema_errors: bool = False,
        label: str = "",
    ) -> pd.DataFrame:
        """Generate a batch of employee records."""
        # Base distributions (shifted by drift_factor)
        age_mean = 35 + drift_factor * 8  # drift: older workforce
        satisfaction_mean = 3.5 - drift_factor * 0.8  # drift: lower satisfaction
        overtime_mean = 10 + drift_factor * 15  # drift: more overtime
        salary_mult = 1.0 - drift_factor * 0.15  # drift: lower salaries

        rows: list[dict[str, Any]] = []
        for i in range(n):
            dept = str(self.rng.choice(DEPARTMENTS))
            education = str(self.rng.choice(
                EDUCATION_LEVELS, p=EDUCATION_WEIGHTS,
            ))
            gender = str(self.rng.choice(GENDERS, p=GENDER_WEIGHTS))

            age = int(np.clip(self.rng.normal(age_mean, 8), 22, 62))
            tenure = round(float(np.clip(self.rng.exponential(4.0), 0, 20)), 1)
            salary_base = self._salary_for_dept(dept, education)
            salary = round(salary_base * salary_mult, 2)

            satisfaction = round(float(np.clip(
                self.rng.normal(satisfaction_mean, 0.8), 1.0, 5.0,
            )), 2)
            performance = round(float(np.clip(
                self.rng.normal(3.5, 0.7), 1.0, 5.0,
            )), 2)
            overtime = round(float(np.clip(
                self.rng.exponential(overtime_mean), 0, 80,
            )), 1)
            distance = round(float(self.rng.uniform(1, 80)), 1)
            num_projects = int(np.clip(self.rng.poisson(4), 1, 12))
            last_promo = round(float(np.clip(
                self.rng.exponential(3.0), 0, 15,
            )), 1)
            training_hours = round(float(np.clip(
                self.rng.normal(40, 15), 0, 120,
            )), 1)
            wlb = int(np.clip(self.rng.choice([1, 2, 3, 4], p=[0.1, 0.3, 0.4, 0.2]), 1, 4))
            manager_rating = round(float(np.clip(
                self.rng.normal(3.5, 0.8), 1.0, 5.0,
            )), 2)

            # Target: turnover probability via logistic
            turnover_logit = (
                -2.0
                + 0.3 * (5.0 - satisfaction)
                + 0.2 * (overtime / 20.0)
                + 0.15 * (last_promo / 5.0)
                - 0.1 * (performance / 5.0)
                - 0.1 * (salary / 10000.0)
                + drift_factor * 0.5  # drift increases turnover
            )
            turnover_prob = 1.0 / (1.0 + np.exp(-turnover_logit))
            left = int(self.rng.random() < turnover_prob)

            rows.append({
                "employee_id": i + 1,
                "age": age,
                "gender": gender,
                "department": dept,
                "education_level": education,
                "tenure_years": tenure,
                "monthly_salary": salary,
                "satisfaction_score": satisfaction,
                "performance_rating": performance,
                "overtime_hours_monthly": overtime,
                "distance_from_home_km": distance,
                "num_projects": num_projects,
                "last_promotion_years": last_promo,
                "training_hours_yearly": training_hours,
                "work_life_balance": wlb,
                "manager_rating": manager_rating,
                "left": left,
            })

        df = pd.DataFrame(rows)

        # Inject missing values for production drift
        if inject_missing:
            df = self._inject_missing(df, rate=0.05 + drift_factor * 0.08)

        # Inject schema errors for severe drift
        if inject_schema_errors:
            df = self._inject_schema_errors(df)

        df.attrs["label"] = label
        return df

    def _salary_for_dept(self, dept: str, education: str) -> float:
        """Compute base salary adjusted by department and education."""
        dept_mult: dict[str, float] = {
            "Engineering": 1.3, "Data Science": 1.25, "Product": 1.15,
            "Design": 1.05, "Finance": 1.20, "Human Resources": 0.95,
            "Marketing": 1.0, "Sales": 1.1, "Operations": 0.95, "Legal": 1.15,
        }
        edu_mult: dict[str, float] = {
            "High School": 0.7, "Bachelor": 1.0, "Master": 1.2, "PhD": 1.4,
        }
        base = float(self.rng.lognormal(8.5, 0.3))
        return base * dept_mult.get(dept, 1.0) * edu_mult.get(education, 1.0)

    def _inject_missing(self, df: pd.DataFrame, rate: float) -> pd.DataFrame:
        """Randomly inject NaN values into numeric columns."""
        numeric_cols = [
            "satisfaction_score", "performance_rating",
            "overtime_hours_monthly", "training_hours_yearly",
            "manager_rating",
        ]
        for col in numeric_cols:
            mask = self.rng.random(len(df)) < rate
            df.loc[mask, col] = np.nan
        logger.info("Injected ~{:.0%} missing values", rate)
        return df

    def _inject_schema_errors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Inject schema violations: wrong types, unexpected categories."""
        # Add an unexpected department
        n_bad = max(1, len(df) // 20)
        bad_idx = self.rng.choice(len(df), size=n_bad, replace=False)
        df.loc[bad_idx, "department"] = "Unknown_Dept"

        # Negative salary for a few rows
        neg_idx = self.rng.choice(len(df), size=max(1, len(df) // 50), replace=False)
        df.loc[neg_idx, "monthly_salary"] = -1.0

        logger.info("Injected schema errors: {} bad dept, {} negative salary", n_bad, len(neg_idx))
        return df

    def save_all(
        self,
        output_dir: str | Path,
    ) -> dict[str, Path]:
        """Generate training + 3 months of production data and save."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}

        # Training data
        train_df = self.generate_training_data()
        train_path = output_dir / "training_data.csv"
        train_df.to_csv(train_path, index=False)
        paths["training"] = train_path

        # Production months
        for month in range(1, 4):
            prod_df = self.generate_production_month(month)
            prod_path = output_dir / f"production_month_{month}.csv"
            prod_df.to_csv(prod_path, index=False)
            paths[f"production_month_{month}"] = prod_path

        logger.info("All datasets saved to {}", output_dir)
        return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Generate datasets from the command line."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic HR monitoring datasets",
    )
    parser.add_argument("--employees", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent.parent / "data" / "raw",
        ),
    )
    args = parser.parse_args(argv)

    gen = HRDataGenerator(n_employees=args.employees, seed=args.seed)
    gen.save_all(args.output)


if __name__ == "__main__":
    main(sys.argv[1:])
