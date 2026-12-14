"""
Data Preprocessing Stage for ML Pipeline.

This module handles:
- Data cleaning (raw DataFrame): drop incomplete rows, de-duplicate ratings,
  normalise ID / rating types
- Train / test set validation
- Feature engineering summary: for collaborative filtering the only input
  "feature" is the user-item interaction matrix; the models learn latent
  factors (SVD/NMF) or similarities (KNN) from it. This stage therefore
  computes descriptive features of that matrix (activity, popularity,
  sparsity) that are logged to MLflow and used to interpret results,
  instead of hand-crafted features.
"""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from pipeline.utils import to_serializable

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clean_ratings(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean a raw ratings DataFrame.

    Steps (deterministic, so the cleaned data is identical on every run):
        1. Strip whitespace from IDs and keep them as strings
        2. Convert ratings to float, timestamps to int
        3. Drop rows with a missing user, item or rating
        4. Drop duplicate (user, item) pairs, keeping the most recent rating
        5. Restore the original row order (the train/test split depends on it)

    Args:
        df: Raw ratings (output of ``data_ingestion.load_ratings``)

    Returns:
        Tuple of (cleaned DataFrame, cleaning report)
    """
    n_before = len(df)
    cleaned = df.copy()
    cleaned["user_id"] = cleaned["user_id"].astype("string").str.strip()
    cleaned["item_id"] = cleaned["item_id"].astype("string").str.strip()
    cleaned["rating"] = pd.to_numeric(cleaned["rating"], errors="coerce")
    if "timestamp" not in cleaned.columns:
        cleaned["timestamp"] = 0
    cleaned["timestamp"] = pd.to_numeric(cleaned["timestamp"], errors="coerce").fillna(0)

    cleaned = cleaned.dropna(subset=["user_id", "item_id", "rating"])
    n_after_nulls = len(cleaned)

    # Stable sort by timestamp so "last" = most recent; ties keep file order
    cleaned = (
        cleaned.sort_values("timestamp", kind="stable")
        .drop_duplicates(subset=["user_id", "item_id"], keep="last")
        .sort_index()
    )
    cleaned = cleaned.astype({"user_id": str, "item_id": str, "rating": float,
                              "timestamp": "int64"}).reset_index(drop=True)

    report = {
        "rows_before": n_before,
        "rows_after": len(cleaned),
        "null_rows_removed": n_before - n_after_nulls,
        "duplicates_removed": n_after_nulls - len(cleaned),
    }
    logger.info("Cleaning: %s", report)
    return cleaned, report


def validate_trainset(trainset: Any) -> Dict[str, Any]:
    """
    Validate training set and return validation report.

    Args:
        trainset: Surprise trainset object

    Returns:
        Dictionary with validation results
    """
    validation_report = {
        "is_valid": True,
        "n_users": trainset.n_users,
        "n_items": trainset.n_items,
        "n_ratings": trainset.n_ratings,
        "issues": [],
    }

    # Check for minimum data requirements
    if trainset.n_users < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few users (< 10)")

    if trainset.n_items < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few items (< 10)")

    if trainset.n_ratings < 100:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few ratings (< 100)")

    # Check rating scale
    min_rating, max_rating = trainset.rating_scale
    if min_rating < 0:
        validation_report["issues"].append(f"Negative ratings found (min: {min_rating})")

    logger.info(f"Validation report: {validation_report}")
    return validation_report


def validate_testset(testset: List) -> Dict[str, Any]:
    """
    Validate test set.

    Args:
        testset: List of (user_id, item_id, rating) tuples

    Returns:
        Dictionary with validation results
    """
    validation_report = {
        "is_valid": True,
        "n_ratings": len(testset),
        "issues": [],
    }

    if len(testset) < 10:
        validation_report["is_valid"] = False
        validation_report["issues"].append("Too few test ratings (< 10)")

    # Check for missing values
    for _uid, _iid, rating in testset:  # Full check (cheap: one pass)
        if rating is None or rating != rating:  # None or NaN
            validation_report["is_valid"] = False
            validation_report["issues"].append("Missing ratings found")
            break

    logger.info(f"Test set validation: {validation_report}")
    return validation_report


def get_rating_distribution(trainset: Any) -> Dict[str, Any]:
    """
    Calculate rating distribution statistics.

    Raises:
        ValueError: The trainset contains no ratings

    Args:
        trainset: Surprise trainset object

    Returns:
        Dictionary with distribution statistics
    """
    ratings = []
    for uid in trainset.all_users():
        for _iid, rating in trainset.ur[uid]:
            ratings.append(rating)

    ratings = np.array(ratings)
    if ratings.size == 0:
        raise ValueError("Cannot compute a rating distribution on an empty trainset")

    distribution = {
        "mean": float(np.mean(ratings)),
        "std": float(np.std(ratings)),
        "min": float(np.min(ratings)),
        "max": float(np.max(ratings)),
        "median": float(np.median(ratings)),
        "q25": float(np.percentile(ratings, 25)),
        "q75": float(np.percentile(ratings, 75)),
    }

    logger.info(f"Rating distribution: mean={distribution['mean']:.2f}, "
                f"std={distribution['std']:.2f}")
    return distribution


def get_user_activity_stats(trainset: Any) -> Dict[str, Any]:
    """
    Calculate user activity statistics.

    Args:
        trainset: Surprise trainset object

    Returns:
        Dictionary with user activity stats
    """
    user_ratings_counts = [len(trainset.ur[uid]) for uid in trainset.all_users()]
    user_ratings_counts = np.array(user_ratings_counts)

    stats = {
        "mean_ratings_per_user": float(np.mean(user_ratings_counts)),
        "median_ratings_per_user": float(np.median(user_ratings_counts)),
        "min_ratings_per_user": int(np.min(user_ratings_counts)),
        "max_ratings_per_user": int(np.max(user_ratings_counts)),
        "users_with_few_ratings": int(np.sum(user_ratings_counts < 5)),
    }

    logger.info(f"User activity stats: mean={stats['mean_ratings_per_user']:.1f} ratings/user")
    return stats


def get_item_popularity_stats(trainset: Any) -> Dict[str, Any]:
    """
    Calculate item popularity statistics.

    Args:
        trainset: Surprise trainset object

    Returns:
        Dictionary with item popularity stats
    """
    item_ratings_counts = [len(trainset.ir[iid]) for iid in trainset.all_items()]
    item_ratings_counts = np.array(item_ratings_counts)

    stats = {
        "mean_ratings_per_item": float(np.mean(item_ratings_counts)),
        "median_ratings_per_item": float(np.median(item_ratings_counts)),
        "min_ratings_per_item": int(np.min(item_ratings_counts)),
        "max_ratings_per_item": int(np.max(item_ratings_counts)),
        "items_with_few_ratings": int(np.sum(item_ratings_counts < 5)),
    }

    logger.info(f"Item popularity stats: mean={stats['mean_ratings_per_item']:.1f} ratings/item")
    return stats


def get_interaction_matrix_stats(trainset: Any) -> Dict[str, Any]:
    """
    Describe the user-item interaction matrix (the model's input "features").

    Args:
        trainset: Surprise trainset object

    Returns:
        Dictionary with matrix shape, density and sparsity
    """
    n_cells = trainset.n_users * trainset.n_items
    density = trainset.n_ratings / n_cells if n_cells else 0.0
    stats = {
        "n_users": trainset.n_users,
        "n_items": trainset.n_items,
        "n_ratings": trainset.n_ratings,
        "density": density,
        "sparsity": 1 - density,
    }
    logger.info(f"Interaction matrix: {trainset.n_users}x{trainset.n_items}, "
                f"sparsity={stats['sparsity']:.4f}")
    return stats


def preprocess_data(trainset: Any, testset: List) -> Dict[str, Any]:
    """
    Run all preprocessing steps and return comprehensive report.

    Args:
        trainset: Surprise trainset object
        testset: Test set as list of tuples

    Returns:
        Dictionary with all preprocessing results
    """
    logger.info("Starting data preprocessing...")

    report = {
        "trainset_validation": validate_trainset(trainset),
        "testset_validation": validate_testset(testset),
        "rating_distribution": get_rating_distribution(trainset),
        "user_activity": get_user_activity_stats(trainset),
        "item_popularity": get_item_popularity_stats(trainset),
        "interaction_matrix": get_interaction_matrix_stats(trainset),
    }

    # Overall status
    report["preprocessing_successful"] = (
        report["trainset_validation"]["is_valid"] and
        report["testset_validation"]["is_valid"]
    )

    logger.info(f"Preprocessing completed. Success: {report['preprocessing_successful']}")
    return to_serializable(report)


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split

    print("Testing Preprocessing Module")
    print("=" * 50)

    trainset, testset, _ = load_and_split()
    report = preprocess_data(trainset, testset)

    print("\nPreprocessing Report:")
    print(f"  - Successful: {report['preprocessing_successful']}")
    print(f"  - Mean rating: {report['rating_distribution']['mean']:.2f}")
    print(f"  - Ratings per user: {report['user_activity']['mean_ratings_per_user']:.1f}")
    print(f"  - Ratings per item: {report['item_popularity']['mean_ratings_per_item']:.1f}")
