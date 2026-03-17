"""Train a baseline turnover prediction model for monitoring.

Trains a Random Forest on the training dataset and saves the model
plus reference statistics for drift detection.

Usage
-----
    python -m src.data.model_trainer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import get_settings

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = [
    "age", "tenure_years", "monthly_salary", "satisfaction_score",
    "performance_rating", "overtime_hours_monthly", "distance_from_home_km",
    "num_projects", "last_promotion_years", "training_hours_yearly",
    "work_life_balance", "manager_rating",
]

CATEGORICAL_FEATURES = ["gender", "department", "education_level"]

TARGET = "left"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class TurnoverModelTrainer:
    """Train and evaluate a turnover prediction model."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._pipeline: Pipeline | None = None
        self._reference_stats: dict[str, Any] | None = None

    def train(self, df: pd.DataFrame) -> dict[str, float]:
        """Train the model and return evaluation metrics."""
        df_clean = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])

        x = df_clean[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = df_clean[TARGET]

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=self.random_state, stratify=y,
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ],
        )

        self._pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                class_weight="balanced",
            )),
        ])

        self._pipeline.fit(x_train, y_train)

        # Evaluate
        y_pred = self._pipeline.predict(x_test)
        y_prob = self._pipeline.predict_proba(x_test)[:, 1]

        auc = float(roc_auc_score(y_test, y_prob))
        report = classification_report(y_test, y_pred, output_dict=True)

        metrics = {
            "roc_auc": round(auc, 4),
            "precision": round(float(report["weighted avg"]["precision"]), 4),
            "recall": round(float(report["weighted avg"]["recall"]), 4),
            "f1": round(float(report["weighted avg"]["f1-score"]), 4),
            "train_size": len(x_train),
            "test_size": len(x_test),
            "turnover_rate": round(float(y.mean()), 4),
        }

        # Compute reference statistics for drift detection
        self._reference_stats = self._compute_reference_stats(df_clean)

        logger.info("Model trained: AUC={:.4f}, F1={:.4f}", auc, metrics["f1"])
        return metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate predictions for new data."""
        assert self._pipeline is not None, "Model not trained"
        features = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
        # Fill missing for prediction
        for col in NUMERIC_FEATURES:
            if col in features.columns:
                features[col] = features[col].fillna(features[col].median())
        for col in CATEGORICAL_FEATURES:
            if col in features.columns:
                features[col] = features[col].fillna("Unknown")
        result: np.ndarray = self._pipeline.predict_proba(features)[:, 1]
        return result

    def _compute_reference_stats(
        self, df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Compute reference distribution statistics for monitoring."""
        stats: dict[str, Any] = {
            "numeric": {},
            "categorical": {},
            "target_rate": float(df[TARGET].mean()),
            "n_rows": len(df),
        }

        for col in NUMERIC_FEATURES:
            stats["numeric"][col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
                "q25": float(df[col].quantile(0.25)),
                "q75": float(df[col].quantile(0.75)),
            }

        for col in CATEGORICAL_FEATURES:
            stats["categorical"][col] = (
                df[col].value_counts(normalize=True).to_dict()
            )

        return stats

    @property
    def reference_stats(self) -> dict[str, Any]:
        """Return reference statistics."""
        assert self._reference_stats is not None, "Model not trained"
        return self._reference_stats

    @property
    def pipeline(self) -> Pipeline:
        """Return trained pipeline."""
        assert self._pipeline is not None, "Model not trained"
        return self._pipeline

    def save(self, model_dir: str | Path) -> dict[str, Path]:
        """Save model and reference stats."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / "turnover_model.joblib"
        stats_path = model_dir / "reference_stats.joblib"

        joblib.dump(self._pipeline, model_path)
        joblib.dump(self._reference_stats, stats_path)

        logger.info("Model saved to {}", model_path)
        logger.info("Reference stats saved to {}", stats_path)
        return {"model": model_path, "stats": stats_path}

    @classmethod
    def load(cls, model_dir: str | Path) -> TurnoverModelTrainer:
        """Load a trained model and stats."""
        model_dir = Path(model_dir)
        trainer = cls()
        trainer._pipeline = joblib.load(model_dir / "turnover_model.joblib")
        trainer._reference_stats = joblib.load(model_dir / "reference_stats.joblib")
        logger.info("Model loaded from {}", model_dir)
        return trainer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Train model from CLI."""
    parser = argparse.ArgumentParser(description="Train turnover prediction model")
    parser.add_argument(
        "--data",
        type=str,
        default=str(get_settings().project_root / "data" / "raw" / "training_data.csv"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(get_settings().project_root / "models"),
    )
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data)
    trainer = TurnoverModelTrainer()
    metrics = trainer.train(df)
    trainer.save(args.output)

    logger.info("Training complete. Metrics: {}", metrics)


if __name__ == "__main__":
    main(sys.argv[1:])
