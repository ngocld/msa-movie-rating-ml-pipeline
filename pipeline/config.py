"""
Configuration settings for the ML Pipeline.

Every value that may differ between environments (local venv, Docker,
Airflow, CI) can be overridden with an environment variable, so the same
code runs everywhere without edits. Values that define an experiment
(seed, split, hyperparameters) are constants here and are logged to MLflow
with every run, which is what makes a run reproducible.
"""

import os
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back to ``default``."""
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


# =============================================================================
# Paths
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", BASE_DIR / "reports"))

# Create directories if they don't exist
for _directory in (DATA_DIR, MODELS_DIR, ARTIFACTS_DIR, REPORTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# MLflow Configuration
# =============================================================================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "movie-rating-prediction")
MLFLOW_TUNING_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_TUNING_EXPERIMENT_NAME", "hyperparameter-tuning"
)
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "movie-rating-model")
# Alias set on the version that is currently in Production (MLflow >= 2.3)
PRODUCTION_ALIAS = "champion"

# =============================================================================
# Data Configuration
# =============================================================================
DATASET_NAME = "ml-100k"  # MovieLens 100K
# Main ratings file (tab separated: user_id, item_id, rating, timestamp)
RATINGS_FILE = Path(os.getenv("RATINGS_FILE", DATA_DIR / "ml-100k" / "u.data"))
# Folder for new ratings collected in production. Every *.csv / *.tsv / *.data
# file in it is appended to the main file -> the weekly Airflow run retrains
# on "old + new" data without any code change.
NEW_DATA_DIR = Path(os.getenv("NEW_DATA_DIR", DATA_DIR / "new_ratings"))
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
# Download the dataset automatically when the local file is missing
ALLOW_DOWNLOAD = os.getenv("ALLOW_DOWNLOAD", "true").lower() == "true"

RATING_SCALE = (1.0, 5.0)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Minimum data requirements (data validation stage)
MIN_USERS = 10
MIN_ITEMS = 10
MIN_RATINGS = 100

# =============================================================================
# Model Configuration
# =============================================================================
# Available model types (see pipeline.training.MODEL_CLASSES)
#   svd           - matrix factorization (Funk SVD, the Lab 1 model)
#   nmf           - non-negative matrix factorization
#   knn           - k-nearest neighbours (KNNBasic)
#   knn_baseline  - k-nearest neighbours on top of baseline estimates
#   baseline      - global mean + user bias + item bias (reference model)
DEFAULT_MODEL_TYPE = "svd"

# Default hyperparameters for each model type
MODEL_CONFIGS = {
    "svd": {
        "n_factors": 100,
        "n_epochs": 20,
        "lr_all": 0.005,
        "reg_all": 0.02,
    },
    "nmf": {
        "n_factors": 50,
        "n_epochs": 50,
    },
    "knn": {
        "k": 40,
        "sim_options": {
            "name": "cosine",
            "user_based": True,
        },
    },
    "knn_baseline": {
        "k": 40,
        "sim_options": {
            "name": "pearson_baseline",
            "user_based": False,
        },
    },
    "baseline": {},
}

# =============================================================================
# Experiment Configurations for Hyperparameter Tuning
# =============================================================================
# Each family varies one hyperparameter at a time around a reference point so
# the report can attribute a change in RMSE to a single parameter.
EXPERIMENT_CONFIGS = [
    # Reference model: no personalisation beyond user/item biases
    {"model_type": "baseline"},

    # SVD experiments (starter grid + regularisation sweep)
    {"model_type": "svd", "n_factors": 50, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 50, "lr_all": 0.005, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 150, "n_epochs": 30, "lr_all": 0.01, "reg_all": 0.02},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 20, "lr_all": 0.005, "reg_all": 0.05},
    {"model_type": "svd", "n_factors": 100, "n_epochs": 30, "lr_all": 0.01, "reg_all": 0.1},

    # NMF experiments
    {"model_type": "nmf", "n_factors": 15, "n_epochs": 50},
    {"model_type": "nmf", "n_factors": 50, "n_epochs": 50},
    {"model_type": "nmf", "n_factors": 100, "n_epochs": 50},

    # KNN experiments
    {"model_type": "knn", "k": 20, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "cosine", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "pearson", "user_based": True}},
    {"model_type": "knn", "k": 40, "sim_options": {"name": "msd", "user_based": False}},
    {"model_type": "knn_baseline", "k": 40,
     "sim_options": {"name": "pearson_baseline", "user_based": False}},
]

# Number of cross-validation folds computed for every tuning experiment
# (0 disables cross-validation). CV gives a mean +/- std, so the report can
# tell real improvements from noise of a single train/test split.
CV_FOLDS = int(os.getenv("CV_FOLDS", "5"))

# =============================================================================
# Production model / Airflow Configuration
# =============================================================================
# Configuration retrained every week by the Airflow DAG. It is the best
# configuration found by the hyperparameter tuning experiments
# (see reports/EXPERIMENT_REPORT.md). It can be overridden per DAG run
# with "Trigger DAG w/ config".
PRODUCTION_MODEL_CONFIG = {
    "model_type": "svd",
    "n_factors": 100,
    "n_epochs": 30,
    "lr_all": 0.01,
    "reg_all": 0.1,
}

AIRFLOW_DAG_ID = "movie_rating_training"
AIRFLOW_SCHEDULE = "0 0 * * 0"  # Every Sunday at 00:00 (weekly retraining)

# Quality gate: a newly trained model is registered only if its RMSE is below
# this threshold AND not worse than the current Production model.
RMSE_THRESHOLD = _env_float("RMSE_THRESHOLD", 1.0)
# Tolerance when comparing with Production (0.0 = must be at least as good)
PROMOTION_TOLERANCE = _env_float("PROMOTION_TOLERANCE", 0.0)
