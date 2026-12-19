"""
Model Evaluation Stage for ML Pipeline.

This module handles:
- Making predictions on test data
- Calculating evaluation metrics
- Logging metrics to MLflow
- Creating evaluation visualizations
- Over-/underfitting diagnosis (train RMSE and generalization gap)
- K-fold cross-validation of a configuration
"""

import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless backend: works in Docker / Airflow / CI

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
from surprise import accuracy  # noqa: E402
from surprise.model_selection import KFold  # noqa: E402

from pipeline.config import RANDOM_STATE  # noqa: E402
from pipeline.exceptions import ModelEvaluationError  # noqa: E402
from pipeline.utils import write_json  # noqa: E402

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Model evaluation
# =============================================================================
def evaluate_model(
    model: Any,
    testset: List,
    run_id: Optional[str],
    log_to_mlflow: bool = True
) -> Dict[str, float]:
    """
    Evaluate model and log metrics to MLflow.

    Steps:
        1. Predict every (user, item) pair of the test set
        2. Compute RMSE, MAE and additional metrics (MSE, MAPE, coverage...)
        3. If ``log_to_mlflow``: resume the training run and log the metrics,
           two evaluation plots and a text/JSON evaluation report

    Args:
        model: Trained Surprise model
        testset: Test set as list of (user, item, rating) tuples
        run_id: MLflow run ID to log metrics to
        log_to_mlflow: Whether to log metrics to MLflow

    Returns:
        Dictionary with evaluation metrics. Always contains 'rmse' and 'mae'.

    Raises:
        ModelEvaluationError: Empty test set, missing run_id or prediction failure

    Example:
        metrics = evaluate_model(model, testset, run_id)
        print(f"RMSE: {metrics['rmse']:.4f}")
    """
    if not testset:
        raise ModelEvaluationError("Cannot evaluate on an empty test set")
    if log_to_mlflow and not run_id:
        raise ModelEvaluationError("run_id is required when log_to_mlflow=True")

    logger.info(f"Evaluating model on {len(testset)} ratings...")
    try:
        start = time.perf_counter()
        predictions = model.test(testset)
        predict_time = time.perf_counter() - start
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
    except Exception as e:
        raise ModelEvaluationError(f"Prediction on the test set failed: {e}") from e

    metrics = {"rmse": float(rmse), "mae": float(mae)}
    metrics.update(calculate_additional_metrics(predictions))
    metrics["predict_time_sec"] = predict_time

    if log_to_mlflow:
        _log_evaluation(run_id, metrics, predictions)

    logger.info(f"Evaluation complete. RMSE={rmse:.4f}, MAE={mae:.4f}")
    return metrics


def _log_evaluation(run_id: str, metrics: Dict[str, float], predictions: List) -> None:
    """Resume ``run_id`` and log metrics, plots and the evaluation report."""
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("evaluated", "true")
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})

        for name, plot_fn in (
            ("prediction_distribution.png", create_prediction_distribution_plot),
            ("error_by_rating.png", create_error_by_rating_plot),
        ):
            fig = plot_fn(predictions)
            try:
                mlflow.log_figure(fig, f"plots/{name}")
            finally:
                plt.close(fig)

        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "evaluation_report.txt"
            save_evaluation_report(metrics, str(report_path))
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")
            json_path = write_json(metrics, Path(tmp) / "metrics.json")
            mlflow.log_artifact(str(json_path), artifact_path="evaluation")


def calculate_additional_metrics(predictions: List) -> Dict[str, float]:
    """
    Calculate additional evaluation metrics beyond RMSE and MAE.

    Metrics:
        - mse: Mean Squared Error
        - mape: Mean Absolute Percentage Error in % (ratings are >= 1, the
          zero mask only protects against division by zero)
        - coverage: share of test pairs the model could really predict
          (Surprise flags the others ``was_impossible`` and falls back to the
          global mean, e.g. unknown users/items or KNN without neighbours)
        - within_0_5 / within_1: share of predictions within 0.5 / 1 star
        - mean_error: average (predicted - actual); > 0 means over-estimation
        - n_predictions: number of test pairs

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Dictionary with additional metrics
    """
    if not predictions:
        return {"n_predictions": 0}

    actuals = np.array([pred.r_ui for pred in predictions], dtype=float)
    estimated = np.array([pred.est for pred in predictions], dtype=float)
    errors = estimated - actuals
    abs_errors = np.abs(errors)

    non_zero_mask = actuals != 0
    mape = (
        float(np.mean(abs_errors[non_zero_mask] / actuals[non_zero_mask]) * 100)
        if np.any(non_zero_mask) else None
    )
    impossible = sum(
        1 for pred in predictions if (pred.details or {}).get("was_impossible", False)
    )

    return {
        "mse": float(np.mean(errors ** 2)),
        "mape": mape,
        "coverage": 1 - impossible / len(predictions),
        "within_0_5": float(np.mean(abs_errors <= 0.5)),
        "within_1": float(np.mean(abs_errors <= 1.0)),
        "mean_error": float(np.mean(errors)),
        "n_predictions": len(predictions),
    }


# =============================================================================
# Over- / underfitting diagnosis
# =============================================================================
def evaluate_train_fit(
    model: Any,
    trainset: Any,
    test_rmse: Optional[float] = None,
    run_id: Optional[str] = None,
) -> Dict[str, float]:
    """
    RMSE on the training data itself, to tell overfitting from underfitting.

    - ``train_rmse`` much lower than the test RMSE (large
      ``generalization_gap``) -> the model memorises the training ratings
      (overfitting).
    - ``train_rmse`` close to the test RMSE and both high -> the model is too
      simple or not trained enough (underfitting).

    Note: for neighbourhood models (KNN) the user's own rating is one of its
    neighbours' ratings at training time, so their train RMSE is optimistic
    by construction; compare gaps within one model family.

    Args:
        model: Trained Surprise model
        trainset: The Surprise Trainset the model was fitted on
        test_rmse: Hold-out RMSE of the same model (enables the gap)
        run_id: If given, the metrics are logged to this MLflow run

    Returns:
        ``{"train_rmse": float}`` plus ``"generalization_gap"``
        (test RMSE - train RMSE) when ``test_rmse`` is given

    Raises:
        ModelEvaluationError: Prediction on the training data failed
    """
    try:
        predictions = model.test(trainset.build_testset())
        metrics = {"train_rmse": float(accuracy.rmse(predictions, verbose=False))}
    except Exception as e:
        raise ModelEvaluationError(f"Prediction on the training set failed: {e}") from e
    if test_rmse is not None:
        metrics["generalization_gap"] = float(test_rmse) - metrics["train_rmse"]
    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
    return metrics


# =============================================================================
# Cross-validation
# =============================================================================
def cross_validate_config(
    data: Any,
    model_type: str,
    model_params: Dict[str, Any],
    n_folds: int = 5,
    run_id: Optional[str] = None,
) -> Dict[str, float]:
    """
    K-fold cross-validation of one configuration (reproducible folds).

    A single train/test split can favour one model by chance; the mean and
    standard deviation over K folds show whether a difference is real.

    Args:
        data: Surprise Dataset to split into folds (not a Trainset). For model
            selection pass only the training split
            (``data_ingestion.trainset_to_dataset``) so the hold-out test set
            stays unseen.
        model_type: Type of model
        model_params: Hyperparameters
        n_folds: Number of folds (>= 2)
        run_id: If given, metrics are logged to this MLflow run
            (``cv_rmse_mean``, ``cv_rmse_std``, ... and one step per fold)

    Returns:
        Dictionary with cv_rmse_mean/std, cv_mae_mean/std and the per-fold
        values ``cv_rmse_folds`` (list, not logged as a metric)

    Raises:
        ValueError: ``n_folds`` < 2
    """
    from pipeline.training import build_model  # avoid an import cycle

    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    rmses, maes = [], []
    folds = KFold(n_splits=n_folds, random_state=RANDOM_STATE, shuffle=True)
    for fold, (trainset, testset) in enumerate(folds.split(data), start=1):
        model = build_model(model_type, **model_params)
        model.fit(trainset)
        predictions = model.test(testset)
        rmses.append(accuracy.rmse(predictions, verbose=False))
        maes.append(accuracy.mae(predictions, verbose=False))
        logger.info(f"  CV fold {fold}/{n_folds}: RMSE={rmses[-1]:.4f}")

    cv_metrics = {
        "cv_rmse_mean": float(np.mean(rmses)),
        "cv_rmse_std": float(np.std(rmses)),
        "cv_mae_mean": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
    }
    if run_id:
        with mlflow.start_run(run_id=run_id):
            mlflow.log_param("cv_folds", n_folds)
            mlflow.log_metrics(cv_metrics)
            for step, (r, m) in enumerate(zip(rmses, maes, strict=False), start=1):
                mlflow.log_metric("cv_fold_rmse", r, step=step)
                mlflow.log_metric("cv_fold_mae", m, step=step)
    return {**cv_metrics, "cv_rmse_folds": [float(r) for r in rmses]}


# =============================================================================
# Visualization Functions (PROVIDED)
# =============================================================================
def create_prediction_distribution_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing prediction vs actual rating distribution.

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Matplotlib figure
    """
    actuals = [pred.r_ui for pred in predictions]
    estimated = [pred.est for pred in predictions]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot 1: Scatter plot of actual vs predicted
    axes[0].scatter(actuals, estimated, alpha=0.1, s=1)
    axes[0].plot([1, 5], [1, 5], 'r--', label='Perfect prediction')
    axes[0].set_xlabel('Actual Rating')
    axes[0].set_ylabel('Predicted Rating')
    axes[0].set_title('Actual vs Predicted Ratings')
    axes[0].legend()

    # Plot 2: Distribution of actual ratings
    axes[1].hist(actuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Rating')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Actual Ratings')

    # Plot 3: Distribution of prediction errors
    errors = np.array(estimated) - np.array(actuals)
    axes[2].hist(errors, bins=50, edgecolor='black', alpha=0.7)
    axes[2].axvline(x=0, color='r', linestyle='--')
    axes[2].set_xlabel('Prediction Error')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Distribution of Prediction Errors')

    plt.tight_layout()
    return fig


def create_error_by_rating_plot(predictions: List) -> plt.Figure:
    """
    Create a plot showing error distribution by actual rating.

    Args:
        predictions: List of Surprise Prediction objects

    Returns:
        Matplotlib figure
    """
    # Group predictions by actual rating
    rating_groups = {}
    for pred in predictions:
        rating = round(pred.r_ui)
        if rating not in rating_groups:
            rating_groups[rating] = []
        rating_groups[rating].append(pred.est - pred.r_ui)

    fig, ax = plt.subplots(figsize=(10, 6))

    ratings = sorted(rating_groups.keys())
    positions = range(len(ratings))

    ax.boxplot(
        [rating_groups[r] for r in ratings],
        positions=positions,
        widths=0.6
    )

    ax.set_xticklabels([str(r) for r in ratings])
    ax.set_xlabel('Actual Rating')
    ax.set_ylabel('Prediction Error')
    ax.set_title('Prediction Error by Actual Rating')
    ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)

    return fig


def save_evaluation_report(metrics: Dict, filepath: str) -> None:
    """
    Save evaluation metrics to a text file.

    Args:
        metrics: Dictionary of metrics
        filepath: Path to save the report
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("Model Evaluation Report\n")
        f.write("=" * 40 + "\n\n")

        for name, value in metrics.items():
            if isinstance(value, float):
                f.write(f"{name}: {value:.4f}\n")
            else:
                f.write(f"{name}: {value}\n")

    logger.info(f"Evaluation report saved to {filepath}")


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    print("Testing Evaluation Module")
    print("=" * 50)

    from pipeline.data_ingestion import load_and_split
    from pipeline.training import setup_mlflow, train_model

    setup_mlflow()
    trainset, testset, _ = load_and_split()
    model, run_id = train_model(trainset, model_type="svd", n_factors=50)
    metrics = evaluate_model(model, testset, run_id)
    print(f"Metrics: {metrics}")
