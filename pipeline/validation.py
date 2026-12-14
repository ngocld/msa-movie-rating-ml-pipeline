"""
Data Validation Stage for ML Pipeline.

Checks data quality, schema and statistics of the raw ratings *before* any
model is trained (stage "Data Validation" of the pipeline architecture).

Two levels of findings:
- errors   -> the data cannot be used, the pipeline stops
              (``DataValidationError``); a bad weekly data drop therefore never
              reaches the model registry
- warnings -> the data is usable but needs cleaning (handled by the
              preprocessing stage, e.g. duplicate ratings)
"""

import logging
from typing import Any, Dict, Tuple

import pandas as pd

from pipeline.config import MIN_ITEMS, MIN_RATINGS, MIN_USERS, RATING_SCALE
from pipeline.exceptions import DataValidationError
from pipeline.utils import to_serializable

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("user_id", "item_id", "rating")


def validate_ratings(
    df: pd.DataFrame,
    rating_scale: Tuple[float, float] = RATING_SCALE,
    min_users: int = MIN_USERS,
    min_items: int = MIN_ITEMS,
    min_ratings: int = MIN_RATINGS,
) -> Dict[str, Any]:
    """
    Validate the schema and the content of a ratings DataFrame.

    Checks:
        1. Schema: required columns are present
        2. Volume: enough ratings, users and items to train a model
        3. Completeness: no missing user / item / rating values
        4. Type: ratings are numeric
        5. Range: ratings are inside ``rating_scale``
        6. Uniqueness: duplicate (user, item) pairs (warning only)

    Args:
        df: Raw ratings with columns user_id, item_id, rating[, timestamp]
        rating_scale: (min, max) allowed rating
        min_users: Minimum number of distinct users
        min_items: Minimum number of distinct items
        min_ratings: Minimum number of ratings

    Returns:
        Validation report ``{"is_valid", "errors", "warnings", "checks", ...}``
    """
    errors = []
    warnings = []
    checks: Dict[str, Any] = {}

    # 1. Schema
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    checks["schema_ok"] = not missing_columns
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
        report = _build_report(df, errors, warnings, checks)
        logger.error("Data validation failed: %s", errors)
        return report

    # 2. Volume
    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    checks.update(n_rows=len(df), n_users=n_users, n_items=n_items)
    if len(df) < min_ratings:
        errors.append(f"Too few ratings ({len(df)} < {min_ratings})")
    if n_users < min_users:
        errors.append(f"Too few users ({n_users} < {min_users})")
    if n_items < min_items:
        errors.append(f"Too few items ({n_items} < {min_items})")

    # 3. Completeness
    null_counts = df[list(REQUIRED_COLUMNS)].isna().sum()
    checks["null_counts"] = null_counts.to_dict()
    if null_counts.any():
        errors.append(f"Missing values found: {null_counts[null_counts > 0].to_dict()}")

    # 4. Type
    ratings = pd.to_numeric(df["rating"], errors="coerce")
    n_non_numeric = int(ratings.isna().sum() - df["rating"].isna().sum())
    checks["n_non_numeric_ratings"] = n_non_numeric
    if n_non_numeric:
        errors.append(f"{n_non_numeric} non-numeric ratings found")

    # 5. Range
    low, high = rating_scale
    out_of_range = int(((ratings < low) | (ratings > high)).sum())
    checks["n_out_of_range"] = out_of_range
    if out_of_range:
        errors.append(f"{out_of_range} ratings outside the scale [{low}, {high}]")

    # 6. Uniqueness
    n_duplicates = int(df.duplicated(subset=["user_id", "item_id"]).sum())
    checks["n_duplicate_pairs"] = n_duplicates
    if n_duplicates:
        warnings.append(
            f"{n_duplicates} duplicate (user, item) pairs (latest rating is kept)"
        )

    # Statistics (informational, logged to MLflow / XCom)
    if ratings.notna().any():
        checks["rating_mean"] = float(ratings.mean())
        checks["rating_std"] = float(ratings.std())
        checks["sparsity"] = 1 - len(df) / max(n_users * n_items, 1)

    report = _build_report(df, errors, warnings, checks)
    if errors:
        logger.error("Data validation failed: %s", errors)
    else:
        logger.info(
            "Data validation passed (%d rows, %d users, %d items, %d warning(s))",
            len(df), n_users, n_items, len(warnings),
        )
    return report


def _build_report(df, errors, warnings, checks) -> Dict[str, Any]:
    return to_serializable({
        "is_valid": not errors,
        "n_rows": len(df),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    })


def ensure_valid(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Raise if a validation report contains errors.

    Args:
        report: Output of :func:`validate_ratings`

    Returns:
        The same report (for chaining)

    Raises:
        DataValidationError: The report is not valid
    """
    if not report.get("is_valid", False):
        raise DataValidationError("Data validation failed: " + "; ".join(report["errors"]))
    return report
