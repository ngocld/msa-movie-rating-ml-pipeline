"""
Shared pytest fixtures.

Every test runs against a throw-away MLflow store (SQLite + local artifact
folder in ``tmp_path``): tests never need a running MLflow server and never
pollute the real experiments.
"""

import mlflow
import numpy as np
import pandas as pd
import pytest

from pipeline.data_ingestion import build_dataset, split_data


@pytest.fixture(autouse=True)
def mlflow_tmp(tmp_path, monkeypatch):
    """Point MLflow (tracking + registry + artifacts) to a temporary folder."""
    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-experiment")
    # Local model copies go to tmp as well
    monkeypatch.setattr("pipeline.training.MODELS_DIR", tmp_path)
    mlflow.set_tracking_uri(db_uri)
    for name in ("test-experiment", "test-tuning"):
        mlflow.create_experiment(name, artifact_location=(tmp_path / "artifacts" / name).as_uri())
    mlflow.set_experiment("test-experiment")
    yield db_uri
    if mlflow.active_run():
        mlflow.end_run()


@pytest.fixture
def ratings_df():
    """Small deterministic ratings DataFrame (60 users x 40 items, ~1200 ratings)."""
    rng = np.random.default_rng(0)
    rows = []
    for user in range(60):
        items = rng.choice(40, size=20, replace=False)
        for item in items:
            rows.append((str(user + 1), str(item + 1), float(rng.integers(1, 6)),
                         880000000 + len(rows)))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])


@pytest.fixture
def small_data(ratings_df):
    """(dataset, trainset, testset) built from ``ratings_df``."""
    data = build_dataset(ratings_df)
    trainset, testset = split_data(data, test_size=0.2, random_state=42)
    return data, trainset, testset
