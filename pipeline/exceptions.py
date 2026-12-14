"""
Custom exceptions for the ML Pipeline.

Every stage raises its own exception type, so a caller (CLI, Airflow task,
test) can tell *where* the pipeline failed and react accordingly, instead of
catching a generic ``Exception``. All of them derive from ``PipelineError``.
"""


class PipelineError(Exception):
    """Base class for all pipeline errors."""


class DataIngestionError(PipelineError):
    """The raw data could not be found, downloaded or parsed."""


class DataValidationError(PipelineError):
    """The data does not satisfy the expected schema / quality rules."""


class ModelTrainingError(PipelineError):
    """The model could not be created or trained (bad type / hyperparameters)."""


class ModelEvaluationError(PipelineError):
    """The model could not be evaluated on the test set."""


class ModelRegistryError(PipelineError):
    """A model could not be found, registered or transitioned in the registry."""


class MLflowConnectionError(PipelineError):
    """The MLflow tracking server is not reachable."""


class RunNotFoundError(ModelRegistryError, ValueError):
    """
    No experiment / finished run matches the request.

    Also a ``ValueError`` to keep the contract of the starter code
    (``find_best_run`` raised ``ValueError``).
    """
