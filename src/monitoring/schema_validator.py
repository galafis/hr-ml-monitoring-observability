"""Schema validation and data quality checks for production data.

Validates column types, allowed values, ranges, and detects
unexpected schema changes that indicate pipeline issues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd
from loguru import logger


class ValidationSeverity(str, Enum):
    """Severity level for schema violations."""

    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class SchemaViolation:
    """A single schema validation failure."""

    column: str
    check_type: str
    expected: str
    actual: str
    severity: ValidationSeverity
    n_affected: int = 0
    details: str = ""


@dataclass
class SchemaReport:
    """Complete schema validation report."""

    is_valid: bool
    n_violations: int
    n_warnings: int
    n_errors: int
    n_critical: int
    violations: list[SchemaViolation] = field(default_factory=list)


class SchemaValidator:
    """Validate production data against expected schema."""

    def __init__(
        self,
        expected_columns: list[str],
        expected_dtypes: dict[str, str] | None = None,
        allowed_values: dict[str, list[Any]] | None = None,
        numeric_ranges: dict[str, tuple[float, float]] | None = None,
        strict: bool = True,
    ) -> None:
        self.expected_columns = expected_columns
        self.expected_dtypes = expected_dtypes or {}
        self.allowed_values = allowed_values or {}
        self.numeric_ranges = numeric_ranges or {}
        self.strict = strict

    def validate(self, df: pd.DataFrame) -> SchemaReport:
        """Run all schema checks on a DataFrame."""
        violations: list[SchemaViolation] = []

        violations.extend(self._check_columns(df))
        violations.extend(self._check_dtypes(df))
        violations.extend(self._check_allowed_values(df))
        violations.extend(self._check_numeric_ranges(df))
        violations.extend(self._check_duplicates(df))

        n_warnings = sum(1 for v in violations if v.severity == ValidationSeverity.WARNING)
        n_errors = sum(1 for v in violations if v.severity == ValidationSeverity.ERROR)
        n_critical = sum(1 for v in violations if v.severity == ValidationSeverity.CRITICAL)

        is_valid = n_critical == 0 and (n_errors == 0 if self.strict else True)

        report = SchemaReport(
            is_valid=is_valid,
            n_violations=len(violations),
            n_warnings=n_warnings,
            n_errors=n_errors,
            n_critical=n_critical,
            violations=violations,
        )

        logger.info(
            "Schema validation: valid={}, violations={} (W:{} E:{} C:{})",
            is_valid, len(violations), n_warnings, n_errors, n_critical,
        )
        return report

    def _check_columns(self, df: pd.DataFrame) -> list[SchemaViolation]:
        """Check for missing or extra columns."""
        violations: list[SchemaViolation] = []
        actual_cols = set(df.columns)
        expected_cols = set(self.expected_columns)

        missing = expected_cols - actual_cols
        for col in sorted(missing):
            violations.append(SchemaViolation(
                column=col,
                check_type="missing_column",
                expected="present",
                actual="missing",
                severity=ValidationSeverity.CRITICAL,
                details=f"Required column '{col}' not found",
            ))

        extra = actual_cols - expected_cols - {"left", "prediction"}
        for col in sorted(extra):
            violations.append(SchemaViolation(
                column=col,
                check_type="extra_column",
                expected="not present",
                actual="present",
                severity=ValidationSeverity.WARNING,
                details=f"Unexpected column '{col}' found",
            ))

        return violations

    def _check_dtypes(self, df: pd.DataFrame) -> list[SchemaViolation]:
        """Check column data types."""
        violations: list[SchemaViolation] = []

        for col, expected_dtype in self.expected_dtypes.items():
            if col not in df.columns:
                continue
            actual_dtype = str(df[col].dtype)
            if actual_dtype != expected_dtype:
                # Allow float64 for int64 (NaN coercion)
                if expected_dtype == "int64" and actual_dtype == "float64":
                    continue
                violations.append(SchemaViolation(
                    column=col,
                    check_type="dtype_mismatch",
                    expected=expected_dtype,
                    actual=actual_dtype,
                    severity=ValidationSeverity.ERROR,
                    details=f"Expected {expected_dtype}, got {actual_dtype}",
                ))

        return violations

    def _check_allowed_values(self, df: pd.DataFrame) -> list[SchemaViolation]:
        """Check categorical columns for unexpected values."""
        violations: list[SchemaViolation] = []

        for col, allowed in self.allowed_values.items():
            if col not in df.columns:
                continue
            actual_values = set(df[col].dropna().unique())
            unexpected = actual_values - set(allowed)
            if unexpected:
                violations.append(SchemaViolation(
                    column=col,
                    check_type="unexpected_values",
                    expected=str(sorted(allowed)),
                    actual=str(sorted(unexpected)),
                    severity=ValidationSeverity.ERROR,
                    n_affected=int(df[col].isin(unexpected).sum()),
                    details=f"Found {len(unexpected)} unexpected categories",
                ))

        return violations

    def _check_numeric_ranges(self, df: pd.DataFrame) -> list[SchemaViolation]:
        """Check numeric columns stay within expected ranges."""
        violations: list[SchemaViolation] = []

        for col, (low, high) in self.numeric_ranges.items():
            if col not in df.columns:
                continue
            values = df[col].dropna()
            below = int((values < low).sum())
            above = int((values > high).sum())

            if below > 0:
                violations.append(SchemaViolation(
                    column=col,
                    check_type="below_range",
                    expected=f">= {low}",
                    actual=f"{below} values below minimum",
                    severity=ValidationSeverity.ERROR,
                    n_affected=below,
                    details=f"Min observed: {values.min():.2f}",
                ))
            if above > 0:
                violations.append(SchemaViolation(
                    column=col,
                    check_type="above_range",
                    expected=f"<= {high}",
                    actual=f"{above} values above maximum",
                    severity=ValidationSeverity.WARNING,
                    n_affected=above,
                    details=f"Max observed: {values.max():.2f}",
                ))

        return violations

    @staticmethod
    def _check_duplicates(df: pd.DataFrame) -> list[SchemaViolation]:
        """Check for duplicate employee IDs."""
        violations: list[SchemaViolation] = []
        if "employee_id" in df.columns:
            n_dups = int(df["employee_id"].duplicated().sum())
            if n_dups > 0:
                violations.append(SchemaViolation(
                    column="employee_id",
                    check_type="duplicates",
                    expected="unique",
                    actual=f"{n_dups} duplicates",
                    severity=ValidationSeverity.WARNING,
                    n_affected=n_dups,
                ))
        return violations
