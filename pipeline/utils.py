"""
Shared helpers used by several pipeline stages.

- Reproducibility: global seeding, file hashing, environment info
- Serialization: convert numpy / tuple values to JSON-friendly types
  (required for MLflow params, Airflow XCom and JSON reports)
- Parameter flattening for MLflow (nested dicts such as KNN ``sim_options``)
"""

import hashlib
import json
import logging
import platform
import random
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """
    Seed every random number generator used by the pipeline.

    Surprise algorithms take an explicit ``random_state`` (set in
    ``pipeline.training``); this function additionally seeds Python's and
    NumPy's global generators so that any other randomness is deterministic.

    Args:
        seed: Seed value (``pipeline.config.RANDOM_STATE``)
    """
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("Global random seed set to %d", seed)


def file_sha256(paths: Iterable[Path], chunk_size: int = 1 << 20) -> str:
    """
    Compute one SHA-256 digest over the content of several files.

    The digest identifies the exact data a model was trained on and is logged
    to MLflow, so two runs can be proven to use identical data.

    Args:
        paths: Files to hash (hashed in the given order)
        chunk_size: Read buffer size in bytes

    Returns:
        Hex digest string
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).name.encode("utf-8"))
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                digest.update(chunk)
    return digest.hexdigest()


def to_serializable(value: Any) -> Any:
    """
    Recursively convert a value to plain JSON-serializable Python types.

    numpy scalars -> int/float, numpy arrays and tuples -> lists,
    Path -> str. Dicts and lists are converted element by element.
    """
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_serializable(v) for v in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def flatten_params(params: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """
    Flatten nested parameter dicts for MLflow.

    ``{"k": 40, "sim_options": {"name": "cosine"}}`` becomes
    ``{"k": 40, "sim_options.name": "cosine"}`` so every hyperparameter is a
    separate, sortable and filterable column in the MLflow UI.
    """
    flat: Dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_params(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def write_json(data: Any, path: Path) -> Path:
    """Write ``data`` as pretty JSON (numpy-safe) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(data), f, indent=2, ensure_ascii=False)
    return path


def environment_info() -> Dict[str, str]:
    """Versions of Python and the key libraries (logged as MLflow tags)."""
    import mlflow
    import surprise

    return {
        "python_version": platform.python_version(),
        "surprise_version": surprise.__version__,
        "mlflow_version": mlflow.__version__,
        "numpy_version": np.__version__,
    }
