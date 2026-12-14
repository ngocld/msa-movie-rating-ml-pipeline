"""
Pipeline Runner - Orchestrates all pipeline stages.

This script runs the complete ML pipeline:
1. MLflow setup
2. Data Ingestion        (raw ratings + data fingerprint)
3. Data Validation       (schema / quality checks, stops on errors)
4. Preprocessing         (cleaning, train/test split, feature statistics)
5. Training              (with MLflow tracking)
6. Evaluation            (metrics, plots, report logged to the same run)
7. Model Registration    (optional, champion/challenger)

Every stage is a function of its own module, so the same code is reused by
this CLI, by the experiment runner and by the Airflow DAG.

Usage:
    python -m pipeline.run_pipeline
    python -m pipeline.run_pipeline --model-type svd --n-factors 100 --register
    python -m pipeline.run_pipeline --model-type knn --k 40 --sim-name pearson
"""

import argparse
import json
import logging
import sys
from typing import Any, Dict, Optional

from pipeline.config import (
    DEFAULT_MODEL_TYPE,
    MODEL_CONFIGS,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    TEST_SIZE,
)
from pipeline.data_ingestion import build_dataset, load_ratings, split_data
from pipeline.evaluation import evaluate_model
from pipeline.exceptions import PipelineError
from pipeline.preprocessing import clean_ratings, preprocess_data
from pipeline.registry import register_run
from pipeline.training import list_available_models, setup_mlflow, train_model
from pipeline.utils import set_global_seed, to_serializable
from pipeline.validation import ensure_valid, validate_ratings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

N_STAGES = 6


def run_pipeline(
    model_type: str = DEFAULT_MODEL_TYPE,
    register: bool = False,
    experiment_name: Optional[str] = None,
    run_name: Optional[str] = None,
    **model_params
) -> Dict[str, Any]:
    """
    Run the complete ML pipeline.

    Args:
        model_type: Type of model to train ('svd', 'nmf', 'knn', ...)
        register: Whether to register the model after training
            (only promoted to Production if better than the current one)
        experiment_name: MLflow experiment (default: MLFLOW_EXPERIMENT_NAME)
        run_name: MLflow run name (default: ``pipeline_run_<model_type>``)
        **model_params: Model hyperparameters (default: MODEL_CONFIGS[model_type])

    Returns:
        Dictionary with pipeline results (status + result of every stage)

    Raises:
        PipelineError: A stage failed (the error says which one)
    """
    logger.info("=" * 60)
    logger.info("Starting ML Pipeline")
    logger.info("=" * 60)

    results: Dict[str, Any] = {
        "status": "started",
        "stages": {},
    }
    set_global_seed(RANDOM_STATE)

    try:
        # Stage 1: Setup MLflow
        logger.info(f"\n[Stage 1/{N_STAGES}] Setting up MLflow...")
        setup_mlflow(experiment_name=experiment_name)
        results["stages"]["mlflow_setup"] = "success"

        # Stage 2: Data Ingestion
        logger.info(f"\n[Stage 2/{N_STAGES}] Loading data...")
        raw_df, data_meta = load_ratings()
        results["stages"]["data_ingestion"] = {"status": "success", "metadata": data_meta}

        # Stage 3: Data Validation
        logger.info(f"\n[Stage 3/{N_STAGES}] Validating data...")
        validation_report = ensure_valid(validate_ratings(raw_df))
        results["stages"]["data_validation"] = {
            "status": "success" if not validation_report["warnings"] else "warning",
            "report": validation_report,
        }

        # Stage 4: Preprocessing (cleaning + split + feature statistics)
        logger.info(f"\n[Stage 4/{N_STAGES}] Preprocessing data...")
        clean_df, cleaning_report = clean_ratings(raw_df)
        trainset, testset = split_data(build_dataset(clean_df), TEST_SIZE, RANDOM_STATE)
        preprocess_report = preprocess_data(trainset, testset)
        preprocess_report["cleaning"] = cleaning_report
        if not preprocess_report["preprocessing_successful"]:
            raise PipelineError(f"Preprocessing checks failed: {preprocess_report}")
        results["stages"]["preprocessing"] = {"status": "success", "report": preprocess_report}

        # Stage 5: Training
        logger.info(f"\n[Stage 5/{N_STAGES}] Training {model_type} model...")
        if not model_params:  # Use default params if none provided
            model_params = MODEL_CONFIGS.get(model_type, {})

        model, run_id = train_model(
            trainset,
            model_type=model_type,
            run_name=run_name or f"pipeline_run_{model_type}",
            extra_params={
                "data_hash": data_meta["data_hash"],
                "n_source_files": data_meta["n_source_files"],
                "test_size": TEST_SIZE,
                "split_random_state": RANDOM_STATE,
                "n_train_ratings": trainset.n_ratings,
                "n_test_ratings": len(testset),
            },
            json_artifacts={
                "data/validation_report.json": validation_report,
                "data/preprocessing_report.json": preprocess_report,
            },
            **model_params
        )
        results["stages"]["training"] = {
            "status": "success",
            "run_id": run_id,
            "model_type": model_type,
            "params": model_params
        }

        # Stage 6: Evaluation
        logger.info(f"\n[Stage 6/{N_STAGES}] Evaluating model...")
        metrics = evaluate_model(model, testset, run_id)
        results["stages"]["evaluation"] = {
            "status": "success",
            "metrics": metrics
        }

        # Optional: Register model
        if register:
            logger.info("\n[Optional] Registering model...")
            reg_result = register_run(run_id, model_name=REGISTERED_MODEL_NAME)
            results["stages"]["registration"] = {
                "status": "success",
                "info": reg_result
            }

        results["status"] = "completed"

        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("Pipeline Completed Successfully!")
        logger.info("=" * 60)
        logger.info(f"Model Type: {model_type}")
        logger.info(f"Run ID: {run_id}")
        logger.info(f"RMSE: {metrics['rmse']:.4f}")
        logger.info(f"MAE: {metrics['mae']:.4f}")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        results["status"] = "failed"
        results["error"] = f"{type(e).__name__}: {e}"
        raise

    return to_serializable(results)


def build_model_params(args: argparse.Namespace) -> Dict[str, Any]:
    """Build the hyperparameter dict from the CLI arguments that were given."""
    params: Dict[str, Any] = {}
    for name in ("n_factors", "n_epochs", "lr_all", "reg_all", "k"):
        value = getattr(args, name)
        if value is not None:
            params[name] = value
    if args.sim_name or args.item_based:
        defaults = MODEL_CONFIGS.get(args.model_type, {}).get("sim_options", {})
        params["sim_options"] = {
            "name": args.sim_name or defaults.get("name", "cosine"),
            "user_based": not args.item_based,
        }
    return params


def main(argv: Optional[list] = None) -> int:
    """Main entry point with CLI arguments. Returns the process exit code."""
    parser = argparse.ArgumentParser(
        description="Run the ML Pipeline for Movie Rating Prediction"
    )
    parser.add_argument("--model-type", type=str, default=DEFAULT_MODEL_TYPE,
                        choices=list_available_models(), help="Type of model to train")
    parser.add_argument("--n-factors", type=int, default=None,
                        help="Number of factors (for SVD/NMF)")
    parser.add_argument("--n-epochs", type=int, default=None,
                        help="Number of training epochs (for SVD/NMF)")
    parser.add_argument("--lr-all", type=float, default=None, help="Learning rate (SVD)")
    parser.add_argument("--reg-all", type=float, default=None, help="Regularization (SVD)")
    parser.add_argument("--k", type=int, default=None, help="Number of neighbours (KNN)")
    parser.add_argument("--sim-name", type=str, default=None,
                        choices=["cosine", "msd", "pearson", "pearson_baseline"],
                        help="Similarity measure (KNN)")
    parser.add_argument("--item-based", action="store_true",
                        help="Item-based similarities (KNN, default user-based)")
    parser.add_argument("--experiment-name", type=str, default=None,
                        help="MLflow experiment name")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument("--register", action="store_true",
                        help="Register the model after training")

    args = parser.parse_args(argv)
    model_params = build_model_params(args)

    try:
        results = run_pipeline(
            model_type=args.model_type,
            register=args.register,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            **model_params
        )
    except PipelineError as e:
        logger.error(f"Pipeline error: {e}")
        return 1

    summary = {
        "status": results["status"],
        "run_id": results["stages"]["training"]["run_id"],
        "metrics": results["stages"]["evaluation"]["metrics"],
        "registration": results["stages"].get("registration", {}).get("info"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
