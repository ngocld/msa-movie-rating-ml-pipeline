"""
Model Registry Stage for ML Pipeline.

This module handles:
- Finding the best model from experiments
- Registering models to MLflow Model Registry
- Managing model versions and stages

Promotion policy (champion / challenger): a model is moved to Production
only if it is at least as good as the current Production model, so a bad
weekly retraining can never replace a better model.
"""

import logging
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pipeline.config import (
    MLFLOW_EXPERIMENT_NAME,
    PRODUCTION_ALIAS,
    PROMOTION_TOLERANCE,
    REGISTERED_MODEL_NAME,
)
from pipeline.exceptions import ModelRegistryError, RunNotFoundError

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VALID_STAGES = ("None", "Staging", "Production", "Archived")


@contextmanager
def _stages_api():
    """
    Silence MLflow's stage deprecation warning.

    MLflow 2.9 marks registry *stages* as deprecated in favour of aliases. The
    lab asks for stages, so both are used (stage + "champion" alias); the
    warning is silenced to keep pipeline logs readable.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*Model registry stages.*")
        yield
MODEL_ARTIFACT_PATH = "model"


# =============================================================================
# Find the best run
# =============================================================================
def find_best_run(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "rmse",
    ascending: bool = True
) -> Dict[str, Any]:
    """
    Find the best run from an experiment based on a metric.

    Only FINISHED runs that actually logged ``metric`` are considered, so a
    crashed or still-running run can never be promoted.

    Args:
        experiment_name: Name of the MLflow experiment
        metric: Metric to optimize (default: 'rmse')
        ascending: If True, lower is better (default: True for RMSE)

    Returns:
        Dictionary with best run information:
        {
            'run_id': str,
            'run_name': str,
            'metrics': dict,
            'params': dict,
            'artifact_uri': str
        }

    Raises:
        RunNotFoundError: Experiment missing or no finished run with ``metric``

    Example:
        best = find_best_run(metric='rmse', ascending=True)
        print(f"Best RMSE: {best['metrics']['rmse']}")
    """
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        raise RunNotFoundError(f"Experiment '{experiment_name}' not found")

    order = "ASC" if ascending else "DESC"
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} {order}"],
        max_results=100,
    )
    runs = [run for run in runs if metric in run.data.metrics]

    if not runs:
        raise RunNotFoundError(
            f"No finished run with metric '{metric}' in experiment '{experiment_name}'"
        )

    best_run = runs[0]
    return _run_info(best_run)


def _run_info(run: Any) -> Dict[str, Any]:
    return {
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "metrics": run.data.metrics,
        "params": run.data.params,
        "artifact_uri": run.info.artifact_uri,
    }


# =============================================================================
# Register / transition
# =============================================================================
def register_model(
    run_id: str,
    model_name: str,
    artifact_path: str = MODEL_ARTIFACT_PATH
) -> str:
    """
    Register a model from an MLflow run to the Model Registry.

    Args:
        run_id: MLflow run ID containing the model
        model_name: Name for the registered model
        artifact_path: Path to the model artifact within the run

    Returns:
        Version number of the registered model (as string)

    Raises:
        ModelRegistryError: The run has no MLflow model at ``artifact_path``
            or the registration failed

    Example:
        version = register_model(run_id, "movie-rating-model")
        print(f"Registered model version: {version}")
    """
    client = MlflowClient()
    try:
        artifacts = {a.path for a in client.list_artifacts(run_id)}
    except MlflowException as e:
        raise ModelRegistryError(f"Run '{run_id}' not found: {e}") from e
    if artifact_path not in artifacts:
        raise ModelRegistryError(
            f"Run '{run_id}' has no MLflow model at '{artifact_path}' "
            f"(artifacts: {sorted(artifacts)})"
        )

    model_uri = f"runs:/{run_id}/{artifact_path}"
    logger.info(f"Registering model from {model_uri} as '{model_name}'")

    try:
        result = mlflow.register_model(model_uri, model_name)
        run = client.get_run(run_id)
        client.update_model_version(
            name=model_name,
            version=result.version,
            description=(
                f"{run.data.params.get('model_type', 'unknown')} model from run "
                f"'{run.info.run_name}' (RMSE={run.data.metrics.get('rmse', float('nan')):.4f})"
            ),
        )
        for key in ("model_type", "data_hash"):
            if key in run.data.params:
                client.set_model_version_tag(model_name, result.version, key,
                                             run.data.params[key])
        if "rmse" in run.data.metrics:
            client.set_model_version_tag(model_name, result.version, "rmse",
                                         f"{run.data.metrics['rmse']:.4f}")
    except MlflowException as e:
        raise ModelRegistryError(f"Registration of run '{run_id}' failed: {e}") from e

    logger.info(f"Model registered: {model_name} version {result.version}")
    return str(result.version)


def transition_model_stage(
    model_name: str,
    version: str,
    stage: str = "Production",
    archive_existing: bool = True,
) -> None:
    """
    Transition a model version to a new stage.

    When moving to Staging/Production the versions currently in that stage
    are archived (only one Production model at a time). A version moved to
    Production also gets the ``champion`` alias (MLflow >= 2.3 API).

    Args:
        model_name: Name of the registered model
        version: Version number to transition
        stage: Target stage ('Staging', 'Production', 'Archived', 'None')
        archive_existing: Archive the versions currently in ``stage``

    Raises:
        ModelRegistryError: Invalid stage or transition failure

    Example:
        transition_model_stage("movie-rating-model", "1", "Production")
    """
    if stage not in VALID_STAGES:
        raise ModelRegistryError(f"Invalid stage '{stage}'. Valid stages: {VALID_STAGES}")

    client = MlflowClient()
    logger.info(f"Transitioning {model_name} v{version} to {stage}")

    try:
        with _stages_api():
            client.transition_model_version_stage(
                name=model_name,
                version=str(version),
                stage=stage,
                archive_existing_versions=archive_existing and stage in ("Staging", "Production"),
            )
        if stage == "Production":
            client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, str(version))
    except MlflowException as e:
        raise ModelRegistryError(
            f"Could not move {model_name} v{version} to {stage}: {e}"
        ) from e

    logger.info(f"Model {model_name} v{version} is now in {stage}")


# =============================================================================
# Champion / challenger
# =============================================================================
def get_production_metric(model_name: str, metric: str = "rmse") -> Optional[float]:
    """Value of ``metric`` of the current Production version (None if none)."""
    production = get_production_model(model_name)
    if production is None:
        return None
    run = MlflowClient().get_run(production["run_id"])
    return run.data.metrics.get(metric)


def should_promote(
    candidate_metric: float,
    model_name: str = REGISTERED_MODEL_NAME,
    metric: str = "rmse",
    tolerance: float = PROMOTION_TOLERANCE,
) -> Tuple[bool, str]:
    """
    Decide whether a candidate model should replace the Production model.

    Lower is better (RMSE). The candidate wins if there is no Production
    model yet, or if ``candidate <= production * (1 + tolerance)``.

    Returns:
        Tuple (promote?, human readable reason)
    """
    production_metric = get_production_metric(model_name, metric)
    if production_metric is None:
        return True, "no Production model yet"
    if candidate_metric <= production_metric * (1 + tolerance):
        return True, f"{metric} {candidate_metric:.4f} <= Production {production_metric:.4f}"
    return False, f"{metric} {candidate_metric:.4f} > Production {production_metric:.4f}"


def register_run(
    run_id: str,
    model_name: str = REGISTERED_MODEL_NAME,
    metric: str = "rmse",
    stage: str = "Production",
    only_if_better: bool = True,
) -> Dict[str, Any]:
    """
    Register one run and move it to ``stage`` (used by the Airflow DAG).

    Args:
        run_id: Run to register
        model_name: Registered model name
        metric: Metric used for the champion/challenger comparison
        stage: Target stage
        only_if_better: Skip if the run is worse than the Production model

    Returns:
        Dictionary with 'action' ('registered' | 'skipped' | 'unchanged'),
        'run_id', 'model_name', 'version', 'stage', 'metrics', 'reason'
    """
    run = MlflowClient().get_run(run_id)
    return _register_and_promote(_run_info(run), model_name, metric, stage, only_if_better)


def _register_and_promote(
    run: Dict[str, Any],
    model_name: str,
    metric: str,
    stage: str,
    only_if_better: bool,
) -> Dict[str, Any]:
    result = {
        "run_id": run["run_id"],
        "model_name": model_name,
        "stage": stage,
        "metrics": run["metrics"],
    }
    if metric not in run["metrics"]:
        raise ModelRegistryError(f"Run {run['run_id']} has no metric '{metric}'")

    production = get_production_model(model_name)
    if production and production["run_id"] == run["run_id"]:
        reason = "run is already the Production model"
        logger.info(reason)
        return {**result, "action": "unchanged", "version": production["version"],
                "reason": reason}

    if only_if_better and stage == "Production":
        promote, reason = should_promote(run["metrics"][metric], model_name, metric)
        if not promote:
            logger.info(f"Registration skipped: {reason}")
            return {**result, "action": "skipped",
                    "version": production["version"] if production else None,
                    "reason": reason}
    else:
        reason = "promotion forced"

    version = register_model(run["run_id"], model_name)
    transition_model_stage(model_name, version, stage)
    return {**result, "action": "registered", "version": version, "reason": reason}


def register_best_model(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_name: str = REGISTERED_MODEL_NAME,
    metric: str = "rmse",
    stage: str = "Production",
    only_if_better: bool = True,
) -> Dict[str, Any]:
    """
    Find the best model and register it to the Model Registry.

    1. Finds the best run using find_best_run()
    2. Compares it with the current Production model (champion/challenger)
    3. Registers the model using register_model()
    4. Transitions to the specified stage using transition_model_stage()

    Args:
        experiment_name: Name of the MLflow experiment
        model_name: Name for the registered model
        metric: Metric to optimize (default: 'rmse', lower is better)
        stage: Stage to transition to (default: 'Production')
        only_if_better: Do not replace a better Production model

    Returns:
        Dictionary with registration info:
        {
            'action': 'registered' | 'skipped' | 'unchanged',
            'run_id': str,
            'model_name': str,
            'version': str,
            'stage': str,
            'metrics': dict,
            'reason': str
        }

    Example:
        result = register_best_model()
        print(f"Registered {result['model_name']} v{result['version']}")
    """
    best_run = find_best_run(experiment_name, metric, ascending=True)
    logger.info(f"Best run: {best_run['run_id']} ({best_run['run_name']}) "
                f"with {metric}={best_run['metrics'].get(metric)}")
    return _register_and_promote(best_run, model_name, metric, stage, only_if_better)


# =============================================================================
# Helper Functions (PROVIDED)
# =============================================================================
def list_registered_models() -> List[Dict[str, Any]]:
    """
    List all registered models.

    Returns:
        List of model information dictionaries
    """
    client = MlflowClient()
    models = client.search_registered_models()

    return [
        {
            "name": model.name,
            "latest_versions": [
                {
                    "version": str(v.version),
                    "stage": v.current_stage,
                    "run_id": v.run_id,
                }
                for v in model.latest_versions
            ]
        }
        for model in models
    ]


def get_production_model(model_name: str = REGISTERED_MODEL_NAME) -> Optional[Dict[str, Any]]:
    """
    Get the current production version of a model.

    Args:
        model_name: Name of the registered model

    Returns:
        Dictionary with model info or None if not found
    """
    client = MlflowClient()

    try:
        if not client.search_registered_models(filter_string=f"name = '{model_name}'"):
            return None
        with _stages_api():
            versions = client.get_latest_versions(model_name, stages=["Production"])
        if versions:
            v = versions[0]
            return {
                "name": model_name,
                "version": str(v.version),
                "stage": v.current_stage,
                "run_id": v.run_id,
            }
    except MlflowException as e:
        logger.error(f"Error getting production model: {e}")

    return None


def compare_runs(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric: str = "rmse",
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """
    Get top N runs from an experiment.

    Args:
        experiment_name: Name of the experiment
        metric: Metric to sort by
        top_n: Number of runs to return

    Returns:
        List of run information sorted by metric
    """
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        return []

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} ASC"],
        max_results=top_n
    )

    return [
        {
            "run_id": run.info.run_id,
            "metrics": run.data.metrics,
            "params": run.data.params,
        }
        for run in runs
    ]


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    print("Testing Registry Module")
    print("=" * 50)

    from pipeline.training import setup_mlflow

    setup_mlflow()
    print("\nRegistered models:", list_registered_models())
    print("\nProduction model:", get_production_model())
