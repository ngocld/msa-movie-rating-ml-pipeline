"""
Model Training Stage for ML Pipeline.

This module handles:
- MLflow setup (tracking URI, experiment, connection check)
- Model initialization (validated model type and hyperparameter names:
  a typo raises instead of being silently ignored)
- Model training with a fixed random seed (reproducible)
- MLflow experiment tracking: parameters, tags, training time and artifacts
  (pickled model + MLflow pyfunc model + configuration)
"""

import inspect
import logging
import os
import pickle
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from surprise import NMF, SVD, BaselineOnly, KNNBaseline, KNNBasic

from pipeline.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_CONFIGS,
    MODELS_DIR,
    RANDOM_STATE,
)
from pipeline.exceptions import MLflowConnectionError, ModelTrainingError
from pipeline.mlflow_model import SurpriseRatingModel
from pipeline.utils import environment_info, flatten_params, set_global_seed, write_json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Model Classes Registry
# =============================================================================
MODEL_CLASSES = {
    "svd": SVD,
    "nmf": NMF,
    "knn": KNNBasic,
    "knn_baseline": KNNBaseline,
    "baseline": BaselineOnly,
}

# Algorithms with a random initialisation -> they need an explicit random_state
# to give identical results on every run.
SEEDED_MODELS = {"svd", "nmf"}
# Algorithms that print progress unless verbose=False
VERBOSE_MODELS = {"knn", "knn_baseline", "baseline"}

# Allowed keys of the nested option dicts. Surprise silently ignores unknown
# keys there (and KNNBasic / KNNBaseline also accept **kwargs and ignore
# unknown hyperparameters), so a typo such as {"sim_options": {"nme": ...}}
# or "kk=20" would train a different model than intended without any error.
NESTED_OPTION_KEYS = {
    "sim_options": {"name", "user_based", "min_support", "shrinkage"},
    "bsl_options": {"method", "n_epochs", "reg", "reg_u", "reg_i", "learning_rate"},
}

# Artifact path of the MLflow model inside a run (used by the registry)
MODEL_ARTIFACT_PATH = "model"
PIPELINE_PACKAGE_DIR = Path(__file__).resolve().parent


# =============================================================================
# MLflow setup
# =============================================================================
def check_mlflow_connection(tracking_uri: str, retries: int = 3, timeout: float = 5.0) -> None:
    """
    Fail fast if a remote MLflow server is not reachable.

    Without this check MLflow retries each request for about a minute and
    then fails with a long stack trace in the middle of training.

    Args:
        tracking_uri: MLflow tracking URI (only http/https URIs are checked)
        retries: Number of attempts
        timeout: Timeout of one attempt in seconds

    Raises:
        MLflowConnectionError: The server did not answer
    """
    if not tracking_uri.startswith(("http://", "https://")):
        return  # local file / sqlite store: nothing to check

    url = tracking_uri.rstrip("/") + "/health"
    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError) as e:
            last_error = e
            logger.warning("MLflow not reachable at %s (attempt %d/%d): %s",
                           tracking_uri, attempt, retries, e)
            time.sleep(attempt)
    raise MLflowConnectionError(
        f"Cannot reach MLflow at {tracking_uri} ({last_error}). Start it with "
        "`docker compose up -d mlflow` or `mlflow server --port 5000`, or set "
        "MLFLOW_TRACKING_URI."
    )


def setup_mlflow(
    tracking_uri: Optional[str] = None,
    experiment_name: Optional[str] = None,
    check_connection: bool = True,
) -> str:
    """
    Setup MLflow tracking.

    Args:
        tracking_uri: MLflow tracking server URI. Default: the
            ``MLFLOW_TRACKING_URI`` environment variable, read at call time
            (so Airflow / Docker / tests can redirect tracking).
        experiment_name: Name of the experiment (created if missing)
        check_connection: Verify that a remote server is reachable first

    Returns:
        The experiment ID

    Raises:
        MLflowConnectionError: The tracking server is not reachable
    """
    tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    experiment_name = experiment_name or os.getenv(
        "MLFLOW_EXPERIMENT_NAME", MLFLOW_EXPERIMENT_NAME
    )
    if check_connection:
        check_mlflow_connection(tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment(experiment_name)
    logger.info(f"MLflow configured: URI={tracking_uri}, Experiment={experiment_name}")
    return experiment.experiment_id


# =============================================================================
# Model creation
# =============================================================================
def get_model_class(model_type: str):
    """
    Get the model class for a given model type.

    Args:
        model_type: Type of model ('svd', 'nmf', 'knn', 'knn_baseline', 'baseline')

    Returns:
        Model class from Surprise library

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in MODEL_CLASSES:
        raise ValueError(f"Unknown model type: {model_type}. "
                         f"Supported types: {list(MODEL_CLASSES.keys())}")
    return MODEL_CLASSES[model_type]


def allowed_params(model_type: str) -> Set[str]:
    """
    Hyperparameter names accepted by a model type.

    Taken from the constructor signature of the Surprise class, without
    ``self`` and without ``**kwargs`` (KNN classes accept any keyword and
    ignore the unknown ones, so ``**kwargs`` must not count as "allowed").

    Args:
        model_type: Type of model

    Returns:
        Set of parameter names

    Raises:
        ValueError: If model_type is not supported
    """
    signature = inspect.signature(get_model_class(model_type).__init__)
    return {
        name for name, p in signature.parameters.items()
        if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    }


def validate_hyperparameters(model_type: str, model_params: Dict[str, Any]) -> None:
    """
    Reject hyperparameter names the model does not know (typos).

    Checks the top-level names against :func:`allowed_params` and the keys of
    ``sim_options`` / ``bsl_options`` against :data:`NESTED_OPTION_KEYS`.
    Runs before any MLflow run is opened, so a typo fails fast and leaves no
    half-finished run behind.

    Args:
        model_type: Type of model
        model_params: Hyperparameters given by the caller

    Raises:
        ModelTrainingError: Unknown model type, unknown hyperparameter or
            unknown key in a nested option dict
    """
    try:
        allowed = allowed_params(model_type)
    except ValueError as e:
        raise ModelTrainingError(str(e)) from e

    unknown = sorted(set(model_params) - allowed)
    if unknown:
        raise ModelTrainingError(
            f"Unknown hyperparameter(s) for '{model_type}': {unknown}. "
            f"Allowed: {sorted(allowed)}"
        )
    for option, keys in NESTED_OPTION_KEYS.items():
        value = model_params.get(option)
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ModelTrainingError(f"'{option}' must be a dict, got {type(value).__name__}")
        unknown_keys = sorted(set(value) - keys)
        if unknown_keys:
            raise ModelTrainingError(
                f"Unknown key(s) in {option} for '{model_type}': {unknown_keys}. "
                f"Allowed: {sorted(keys)}"
            )


def resolve_params(model_type: str, model_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Complete user hyperparameters with the settings needed for reproducibility.

    - ``random_state`` for algorithms with random initialisation
    - ``verbose=False`` for algorithms that print progress

    Args:
        model_type: Type of model
        model_params: Hyperparameters given by the caller

    Returns:
        New dict of the exact parameters passed to the model constructor
    """
    params = dict(model_params)
    if model_type in SEEDED_MODELS:
        params.setdefault("random_state", RANDOM_STATE)
    if model_type in VERBOSE_MODELS:
        params.setdefault("verbose", False)
    return params


def build_model(model_type: str, **model_params) -> Any:
    """
    Create an (untrained) Surprise model.

    Args:
        model_type: Type of model
        **model_params: Hyperparameters

    Returns:
        Model instance

    Raises:
        ModelTrainingError: Unknown model type or invalid hyperparameters
    """
    try:
        model_class = get_model_class(model_type)
    except ValueError as e:
        raise ModelTrainingError(str(e)) from e

    validate_hyperparameters(model_type, model_params)
    params = resolve_params(model_type, model_params)
    try:
        return model_class(**params)
    except TypeError as e:  # unexpected keyword argument, wrong type...
        raise ModelTrainingError(
            f"Invalid hyperparameters for '{model_type}': {params} ({e})"
        ) from e


# =============================================================================
# Training
# =============================================================================
def train_model(
    trainset: Any,
    model_type: str = "svd",
    run_name: Optional[str] = None,
    *,
    extra_params: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, str]] = None,
    json_artifacts: Optional[Dict[str, Any]] = None,
    log_mlflow_model: bool = True,
    **model_params
) -> Tuple[Any, str]:
    """
    Train a recommendation model and log to MLflow.

    Logged to the MLflow run:
        - params: ``model_type``, every hyperparameter (nested dicts are
          flattened, e.g. ``sim_options.name``), ``random_state`` and
          ``extra_params`` (data hash, split settings...)
        - tags: model type, trigger (manual / airflow), library versions
        - metrics: ``train_time_sec``
        - artifacts: ``model_pkl/`` (pickled Surprise model, same format as
          Lab 1), ``model/`` (MLflow pyfunc model, used by the registry),
          ``config/model_config.json`` and every ``json_artifacts`` entry

    Args:
        trainset: Surprise trainset object
        model_type: Type of model ('svd', 'nmf', 'knn', 'knn_baseline', 'baseline')
        run_name: Optional name for the MLflow run
        extra_params: Additional run parameters (e.g. data fingerprint)
        tags: Additional run tags
        json_artifacts: {"folder/name.json": data} reports to store with the run
        log_mlflow_model: Log the pyfunc model (needed for registration)
        **model_params: Model hyperparameters

    Returns:
        Tuple of (trained_model, run_id)

    Raises:
        ModelTrainingError: Invalid model type / hyperparameters or training failure

    Example:
        model, run_id = train_model(
            trainset,
            model_type='svd',
            n_factors=100,
            n_epochs=20
        )
    """
    # Validate before opening a run, so a typo does not create a failed run
    model = build_model(model_type, **model_params)
    resolved_params = resolve_params(model_type, model_params)
    resolved_params.pop("verbose", None)
    set_global_seed(RANDOM_STATE)

    run_tags = {
        "model_type": model_type,
        "pipeline_stage": "training",
        "pipeline_trigger": os.getenv("PIPELINE_TRIGGER", "manual"),
        **environment_info(),
        **(tags or {}),
    }

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        try:
            # Log parameters
            mlflow.set_tags(run_tags)
            mlflow.log_param("model_type", model_type)
            mlflow.log_params(flatten_params(resolved_params))
            if extra_params:
                mlflow.log_params(flatten_params(extra_params))

            # Train model
            logger.info(f"Training {model_type} model with {resolved_params}...")
            start = time.perf_counter()
            model.fit(trainset)
            train_time = time.perf_counter() - start
            mlflow.log_metric("train_time_sec", train_time)

            # Save and log model artifacts
            _log_model_artifacts(model, model_type, resolved_params, json_artifacts,
                                 log_mlflow_model)
        except Exception as e:
            mlflow.set_tag("error", f"{type(e).__name__}: {e}"[:500])
            logger.error(f"Training failed (run {run_id}): {e}")
            raise ModelTrainingError(f"Training of '{model_type}' failed: {e}") from e

        logger.info(f"Training complete in {train_time:.1f}s. Run ID: {run_id}")
        return model, run_id


def _log_model_artifacts(
    model: Any,
    model_type: str,
    params: Dict[str, Any],
    json_artifacts: Optional[Dict[str, Any]],
    log_mlflow_model: bool,
) -> None:
    """Save the trained model locally and log every artifact of the run."""
    # Local copy of the latest model of each type (starter behaviour)
    model_path = MODELS_DIR / f"model_{model_type}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    mlflow.log_artifact(str(model_path), artifact_path="model_pkl")

    with tempfile.TemporaryDirectory() as tmp:
        config_path = write_json({"model_type": model_type, **params},
                                 Path(tmp) / "model_config.json")
        mlflow.log_artifact(str(config_path), artifact_path="config")

        for name, data in (json_artifacts or {}).items():
            path = write_json(data, Path(tmp) / Path(name).name)
            folder = str(Path(name).parent)
            mlflow.log_artifact(str(path), artifact_path=None if folder == "." else folder)

    if log_mlflow_model:
        input_example = pd.DataFrame({"user_id": ["196", "186"], "item_id": ["242", "302"]})
        preview = SurpriseRatingModel()  # only used to compute the output schema
        preview.model = model
        signature = infer_signature(input_example, preview.predict(None, input_example))
        mlflow.pyfunc.log_model(
            artifact_path=MODEL_ARTIFACT_PATH,
            python_model=SurpriseRatingModel(),
            artifacts={"surprise_model": str(model_path)},
            code_path=[str(PIPELINE_PACKAGE_DIR)],
            signature=signature,
            input_example=input_example,
            pip_requirements=[
                "scikit-surprise==1.1.5",
                "pandas==2.1.3",
                "numpy==1.26.2",
                f"mlflow=={mlflow.__version__}",
            ],
        )


def train_with_config(trainset: Any, config: Dict[str, Any], **kwargs) -> Tuple[Any, str]:
    """
    Train model using a configuration dictionary.

    Args:
        trainset: Surprise trainset object
        config: Configuration dictionary with model_type and hyperparameters
        **kwargs: Forwarded to :func:`train_model` (run_name, tags...)

    Returns:
        Tuple of (trained_model, run_id)

    Raises:
        ModelTrainingError: ``model_type`` missing from the config

    Example:
        config = {"model_type": "svd", "n_factors": 100, "n_epochs": 20}
        model, run_id = train_with_config(trainset, config)
    """
    config_copy = dict(config)  # never modify the caller's dict
    model_type = config_copy.pop("model_type", None)
    if model_type is None:
        raise ModelTrainingError(f"Config has no 'model_type': {config}")
    return train_model(trainset, model_type=model_type, **kwargs, **config_copy)


# =============================================================================
# Helper functions
# =============================================================================
def get_default_params(model_type: str) -> Dict[str, Any]:
    """
    Get default parameters for a model type.

    Args:
        model_type: Type of model

    Returns:
        Dictionary of default parameters
    """
    return MODEL_CONFIGS.get(model_type, {})


def list_available_models() -> list:
    """
    List all available model types.

    Returns:
        List of model type names
    """
    return list(MODEL_CLASSES.keys())


# =============================================================================
# Main execution for testing
# =============================================================================
if __name__ == "__main__":
    from pipeline.data_ingestion import load_and_split

    print("Testing Training Module")
    print("=" * 50)

    setup_mlflow()
    trainset, testset, _ = load_and_split()

    model, run_id = train_model(
        trainset,
        model_type="svd",
        run_name="test_run",
        n_factors=50,
        n_epochs=10
    )
    print(f"Model trained. Run ID: {run_id}")
    print("\nAvailable models:", list_available_models())
    print("Default SVD params:", get_default_params("svd"))
