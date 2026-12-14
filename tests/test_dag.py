"""
Structure tests of the Airflow DAG.

Airflow does not run natively on Windows, so these tests are skipped when
Airflow is not installed. Run them inside the Airflow image:

    docker compose exec airflow-scheduler python /opt/airflow/scripts/check_dag.py
or (with Airflow installed) simply ``pytest tests/test_dag.py``.
"""

from pathlib import Path

import pytest

pytest.importorskip("airflow")

from airflow.models import DagBag  # noqa: E402

DAG_ID = "movie_rating_training"


@pytest.fixture(scope="module")
def dag():
    dagbag = DagBag(dag_folder=str(Path(__file__).parents[1] / "dags"), include_examples=False)
    assert dagbag.import_errors == {}
    return dagbag.get_dag(DAG_ID)


def test_dag_loaded(dag):
    assert dag is not None
    assert len(dag.tasks) == 9


def test_schedule_is_weekly(dag):
    assert dag.schedule_interval == "0 0 * * 0"
    assert dag.catchup is False
    assert dag.max_active_runs == 1


def test_task_order(dag):
    expected = {
        "load_data": {"validate_data"},
        "validate_data": {"preprocess_data"},
        "preprocess_data": {"train_model"},
        "train_model": {"evaluate_model"},
        "evaluate_model": {"decide_registration"},
        "decide_registration": {"register_model", "skip_registration"},
        "register_model": {"cleanup"},
        "skip_registration": {"cleanup"},
        "cleanup": set(),
    }
    for task_id, downstream in expected.items():
        assert dag.get_task(task_id).downstream_task_ids == downstream


def test_cleanup_runs_after_either_branch(dag):
    assert dag.get_task("cleanup").trigger_rule == "none_failed_min_one_success"
