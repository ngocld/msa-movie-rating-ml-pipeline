"""
Airflow DAG for ML Training Pipeline.

This DAG orchestrates the weekly retraining of the movie rating model:

    load_data -> validate_data -> preprocess_data -> train_model -> evaluate_model
        -> decide_registration -> [register_model | skip_registration] -> cleanup

1. Load Data          raw ratings (MovieLens + new ratings in data/new_ratings/)
2. Validate Data      schema / quality checks; bad data fails the run (no retry)
3. Preprocess Data    cleaning, train/test split, feature statistics
4. Train Model        MLflow run in experiment "movie-rating-prediction"
5. Evaluate Model     metrics + plots logged to the same MLflow run
6. Decide             quality gate: RMSE < threshold AND not worse than Production
7. Register Model     new version in the Model Registry -> Production (+ "champion")
8. Cleanup            remove the run's temporary files

Schedule: every Sunday at 00:00 (``0 0 * * 0``), no catch-up, one run at a
time. The model configuration can be overridden per run with
"Trigger DAG w/ config", e.g. ``{"model_config": {"model_type": "knn", "k": 40}}``.

Usage:
    docker compose up -d        (this folder is mounted into Airflow)
    Access Airflow UI at http://localhost:8080
"""

import os
import pickle
import re
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add project root to path (the pipeline package lives next to dags/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airflow import DAG  # noqa: E402
from airflow.exceptions import AirflowFailException  # noqa: E402
from airflow.models.param import Param  # noqa: E402
from airflow.operators.empty import EmptyOperator  # noqa: E402
from airflow.operators.python import BranchPythonOperator, PythonOperator  # noqa: E402

from pipeline.config import (  # noqa: E402
    AIRFLOW_DAG_ID,
    AIRFLOW_SCHEDULE,
    PRODUCTION_MODEL_CONFIG,
    REGISTERED_MODEL_NAME,
    RMSE_THRESHOLD,
)

# Heavy imports (surprise, mlflow, pandas) are done inside the task functions:
# the scheduler parses this file every 30 s and must stay fast.

WORK_ROOT = Path(os.getenv("AIRFLOW_WORK_DIR", "/tmp/airflow_ml_pipeline"))

# =============================================================================
# Default Arguments
# =============================================================================
default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(minutes=30),
}


# =============================================================================
# Helpers
# =============================================================================
def _work_dir(context) -> Path:
    """Temporary folder of THIS DAG run (concurrent / retried runs never collide)."""
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", context["run_id"])
    path = WORK_ROOT / safe_run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load(path: Path):
    if not Path(path).is_file():
        raise AirflowFailException(f"Intermediate file missing: {path} (upstream task output)")
    with open(path, "rb") as f:
        return pickle.load(f)


def _pull(context, task_id: str, key: str):
    return context['ti'].xcom_pull(task_ids=task_id, key=key)


# =============================================================================
# Task Functions
# =============================================================================
def load_data_task(**context):
    """
    Task 1: Load raw data.

    1. Loads the ratings (MovieLens + new ratings files)
    2. Saves them to the run's temporary folder
    3. Pushes the data path and metadata (sources, data_hash) via XCom
    """
    from pipeline.data_ingestion import load_ratings
    from pipeline.utils import to_serializable

    print("Loading data...")
    df, metadata = load_ratings()

    tmp_dir = _work_dir(context)
    _save(df, tmp_dir / "raw_ratings.pkl")

    context['ti'].xcom_push(key='data_path', value=str(tmp_dir))
    context['ti'].xcom_push(key='data_meta', value=to_serializable(metadata))

    print(f"Data loaded: {len(df)} ratings, data_hash={metadata['data_hash'][:12]}")
    return "Data loaded successfully"


def validate_data_task(**context):
    """
    Task 2: Validate the raw data.

    A data error is not transient, so the task fails immediately
    (AirflowFailException = no retry) and nothing downstream runs: a bad
    data drop can never reach the model registry.
    """
    from pipeline.validation import validate_ratings

    tmp_dir = Path(_pull(context, 'load_data', 'data_path'))
    df = _load(tmp_dir / "raw_ratings.pkl")

    report = validate_ratings(df)
    context['ti'].xcom_push(key='validation_report', value=report)

    if not report["is_valid"]:
        raise AirflowFailException(f"Data validation failed: {report['errors']}")
    print(f"Validation passed with {len(report['warnings'])} warning(s)")
    return "Validation passed"


def preprocess_data_task(**context):
    """
    Task 3: Preprocess data.

    1. Retrieves data path from XCom and loads the raw ratings
    2. Cleans them, builds the Surprise dataset and splits train/test
    3. Runs preprocessing checks using preprocess_data()
    4. Saves trainset/testset and pushes the preprocessing report via XCom
    """
    from pipeline.config import RANDOM_STATE, TEST_SIZE
    from pipeline.data_ingestion import build_dataset, split_data
    from pipeline.preprocessing import clean_ratings, preprocess_data

    tmp_dir = Path(_pull(context, 'load_data', 'data_path'))
    df = _load(tmp_dir / "raw_ratings.pkl")

    clean_df, cleaning_report = clean_ratings(df)
    trainset, testset = split_data(build_dataset(clean_df), TEST_SIZE, RANDOM_STATE)

    report = preprocess_data(trainset, testset)
    report["cleaning"] = cleaning_report
    if not report["preprocessing_successful"]:
        raise AirflowFailException(f"Preprocessing checks failed: {report}")

    _save(trainset, tmp_dir / "trainset.pkl")
    _save(testset, tmp_dir / "testset.pkl")
    context['ti'].xcom_push(key='preprocess_report', value=report)

    return "Preprocessing complete"


def train_model_task(**context):
    """
    Task 4: Train the model with MLflow tracking.

    The configuration comes from the DAG param ``model_config`` (default:
    PRODUCTION_MODEL_CONFIG, the best configuration of the tuning study).
    """
    from pipeline.config import RANDOM_STATE, TEST_SIZE
    from pipeline.training import setup_mlflow, train_model

    tmp_dir = Path(_pull(context, 'load_data', 'data_path'))
    trainset = _load(tmp_dir / "trainset.pkl")
    testset = _load(tmp_dir / "testset.pkl")
    data_meta = _pull(context, 'load_data', 'data_meta')

    config = dict(context['params'].get('model_config') or PRODUCTION_MODEL_CONFIG)
    model_type = config.pop('model_type', 'svd')

    setup_mlflow()
    model, run_id = train_model(
        trainset,
        model_type=model_type,
        run_name=f"airflow_{model_type}_{context['ds']}",
        extra_params={
            "data_hash": data_meta["data_hash"],
            "n_source_files": data_meta["n_source_files"],
            "test_size": TEST_SIZE,
            "split_random_state": RANDOM_STATE,
            "n_train_ratings": trainset.n_ratings,
            "n_test_ratings": len(testset),
        },
        tags={
            "airflow_dag_id": context['dag'].dag_id,
            "airflow_run_id": context['run_id'],
            "airflow_logical_date": context['ds'],
        },
        json_artifacts={
            "data/validation_report.json": _pull(context, 'validate_data', 'validation_report'),
            "data/preprocessing_report.json": _pull(context, 'preprocess_data',
                                                    'preprocess_report'),
        },
        **config,
    )

    # Save model for evaluation
    _save(model, tmp_dir / "model.pkl")
    context['ti'].xcom_push(key='run_id', value=run_id)

    return f"Model trained. Run ID: {run_id}"


def evaluate_model_task(**context):
    """
    Task 5: Evaluate the trained model.

    1. Retrieves model and testset from storage, run_id from XCom
    2. Evaluates using evaluate_model() (metrics + plots logged to MLflow)
    3. Pushes metrics via XCom
    """
    from pipeline.evaluation import evaluate_model
    from pipeline.training import setup_mlflow

    tmp_dir = Path(_pull(context, 'load_data', 'data_path'))
    run_id = _pull(context, 'train_model', 'run_id')
    model = _load(tmp_dir / "model.pkl")
    testset = _load(tmp_dir / "testset.pkl")

    setup_mlflow()
    metrics = evaluate_model(model, testset, run_id)
    context['ti'].xcom_push(key='metrics', value=metrics)

    return f"Evaluation complete. RMSE: {metrics['rmse']:.4f}"


def decide_registration(**context):
    """
    Branch task: Decide whether to register the model (quality gate).

    Returns 'register_model' if RMSE < threshold AND the model is not worse
    than the current Production model, otherwise 'skip_registration'.
    """
    from pipeline.registry import should_promote
    from pipeline.training import setup_mlflow

    metrics = _pull(context, 'evaluate_model', 'metrics') or {}
    rmse = metrics.get('rmse', float('inf'))
    threshold = float(context['params'].get('rmse_threshold', RMSE_THRESHOLD))

    if rmse >= threshold:
        reason = f"RMSE {rmse:.4f} >= threshold {threshold}"
        decision = 'skip_registration'
    else:
        setup_mlflow()
        promote, reason = should_promote(rmse, REGISTERED_MODEL_NAME)
        decision = 'register_model' if promote else 'skip_registration'

    print(f"Decision: {decision} ({reason})")
    context['ti'].xcom_push(key='decision_reason', value=reason)
    return decision


def register_model_task(**context):
    """
    Task 6: Register the model of this run and move it to Production.
    """
    from pipeline.registry import register_run
    from pipeline.training import setup_mlflow

    setup_mlflow()
    run_id = _pull(context, 'train_model', 'run_id')
    result = register_run(run_id, model_name=REGISTERED_MODEL_NAME)
    print(f"Registry: {result['action']} {result['model_name']} "
          f"v{result['version']} ({result['reason']})")
    return result


def cleanup_task(**context):
    """
    Final task: Cleanup temporary files of this run.

    On failure the files are kept (cleanup is skipped) to help debugging.
    """
    tmp_dir = _pull(context, 'load_data', 'data_path')
    if tmp_dir and os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
        print(f"Cleaned up: {tmp_dir}")

    return "Cleanup complete"


# =============================================================================
# DAG Definition
# =============================================================================
with DAG(
    dag_id=AIRFLOW_DAG_ID,  # 'movie_rating_training'
    default_args=default_args,
    description='ML Training Pipeline for Movie Rating Prediction',
    schedule=AIRFLOW_SCHEDULE,  # '0 0 * * 0' = every Sunday at 00:00 (weekly)
    start_date=datetime(2024, 1, 1),
    catchup=False,  # don't run for past dates
    max_active_runs=1,  # never two trainings at the same time
    dagrun_timeout=timedelta(hours=2),
    tags=['ml', 'training', 'movie-rating'],
    params={
        "model_config": Param(
            PRODUCTION_MODEL_CONFIG, type="object",
            description="Model type + hyperparameters to train",
        ),
        "rmse_threshold": Param(
            RMSE_THRESHOLD, type="number", minimum=0,
            description="Maximum RMSE for registration",
        ),
    },
    doc_md=__doc__,
) as dag:

    # Task 1: Load Data
    t_load_data = PythonOperator(task_id='load_data', python_callable=load_data_task)

    # Task 2: Validate Data
    t_validate = PythonOperator(task_id='validate_data', python_callable=validate_data_task)

    # Task 3: Preprocess Data
    t_preprocess = PythonOperator(task_id='preprocess_data',
                                  python_callable=preprocess_data_task)

    # Task 4: Train Model
    t_train = PythonOperator(task_id='train_model', python_callable=train_model_task)

    # Task 5: Evaluate Model
    t_evaluate = PythonOperator(task_id='evaluate_model', python_callable=evaluate_model_task)

    # Task 6: Branch - Decide Registration
    t_decide = BranchPythonOperator(task_id='decide_registration',
                                    python_callable=decide_registration)

    # Task 7a: Register Model
    t_register = PythonOperator(task_id='register_model', python_callable=register_model_task)

    # Task 7b: Skip Registration
    t_skip = EmptyOperator(task_id='skip_registration')

    # Task 8: Cleanup (runs after whichever branch was taken)
    t_cleanup = PythonOperator(
        task_id='cleanup',
        python_callable=cleanup_task,
        trigger_rule='none_failed_min_one_success',
    )

    # Show each function's docstring in the task's "Task Instance Details"
    for task in (t_load_data, t_validate, t_preprocess, t_train, t_evaluate, t_decide,
                 t_register, t_cleanup):
        task.doc_md = task.python_callable.__doc__

    # =========================================================================
    # Task Dependencies
    # =========================================================================
    # load_data -> validate -> preprocess -> train -> evaluate -> decide
    #   -> [register OR skip] -> cleanup
    t_load_data >> t_validate >> t_preprocess >> t_train >> t_evaluate >> t_decide
    t_decide >> [t_register, t_skip]
    [t_register, t_skip] >> t_cleanup
