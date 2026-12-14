"""
Check the Airflow DAG without pytest (runs inside the Airflow image).

    docker compose exec airflow-scheduler python /opt/airflow/scripts/check_dag.py

Exits with code 1 if the DAG has import errors or an unexpected structure.
"""

import sys
from pathlib import Path

from airflow.models import DagBag

DAG_ID = "movie_rating_training"
EXPECTED_EDGES = [
    ("load_data", "validate_data"),
    ("validate_data", "preprocess_data"),
    ("preprocess_data", "train_model"),
    ("train_model", "evaluate_model"),
    ("evaluate_model", "decide_registration"),
    ("decide_registration", "register_model"),
    ("decide_registration", "skip_registration"),
    ("register_model", "cleanup"),
    ("skip_registration", "cleanup"),
]


def main() -> int:
    dags_dir = Path(__file__).resolve().parents[1] / "dags"
    dagbag = DagBag(dag_folder=str(dags_dir), include_examples=False)
    if dagbag.import_errors:
        print(f"Import errors: {dagbag.import_errors}")
        return 1

    dag = dagbag.get_dag(DAG_ID)
    problems = []
    if dag is None:
        problems.append(f"DAG '{DAG_ID}' not found")
    else:
        for upstream, downstream in EXPECTED_EDGES:
            if downstream not in dag.get_task(upstream).downstream_task_ids:
                problems.append(f"missing edge {upstream} >> {downstream}")
        if dag.schedule_interval != "0 0 * * 0":
            problems.append(f"unexpected schedule {dag.schedule_interval}")
        if dag.catchup:
            problems.append("catchup should be False")

    if problems:
        print("DAG check FAILED:\n  - " + "\n  - ".join(problems))
        return 1
    print(f"DAG check OK: {DAG_ID}, {len(dag.tasks)} tasks, schedule={dag.schedule_interval}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
