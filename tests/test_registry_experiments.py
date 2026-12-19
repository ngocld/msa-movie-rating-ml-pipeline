"""Tests for the model registry, the experiment runner and the pipeline CLI."""

import json

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from experiments.run_experiments import (
    generate_experiment_report,
    make_run_name,
    run_single_experiment,
)
from pipeline.exceptions import ModelRegistryError, RunNotFoundError
from pipeline.registry import (
    compare_runs,
    find_best_run,
    get_production_model,
    register_best_model,
    register_model,
    register_run,
    should_promote,
    transition_model_stage,
)
from pipeline.training import train_model

MODEL = "test-model"


def _train(trainset, testset, n_factors):
    """Train + evaluate an SVD run and return its run_id."""
    from pipeline.evaluation import evaluate_model

    model, run_id = train_model(trainset, "svd", n_factors=n_factors, n_epochs=5)
    evaluate_model(model, testset, run_id)
    return run_id


class TestRegistry:
    def test_find_best_run_picks_lowest_rmse(self, small_data):
        _, trainset, testset = small_data
        ids = [_train(trainset, testset, n) for n in (2, 10)]
        best = find_best_run("test-experiment", "rmse")
        rmses = {i: MlflowClient().get_run(i).data.metrics["rmse"] for i in ids}
        assert best["run_id"] == min(rmses, key=rmses.get)
        assert set(best) >= {"run_id", "metrics", "params", "artifact_uri"}

    def test_find_best_run_errors(self):
        with pytest.raises(RunNotFoundError):
            find_best_run("does-not-exist")
        with pytest.raises(ValueError):  # starter contract: ValueError
            find_best_run("test-experiment")  # no runs yet

    def test_register_and_transition(self, small_data):
        _, trainset, testset = small_data
        run_id = _train(trainset, testset, 5)

        version = register_model(run_id, MODEL)
        transition_model_stage(MODEL, version, "Production")

        prod = get_production_model(MODEL)
        assert prod == {"name": MODEL, "version": version, "stage": "Production",
                        "run_id": run_id}
        assert str(MlflowClient().get_model_version_by_alias(MODEL, "champion").version) == version
        loaded = mlflow.pyfunc.load_model(f"models:/{MODEL}/Production")
        assert loaded is not None

    def test_register_requires_model_artifact(self):
        with mlflow.start_run() as run:
            mlflow.log_metric("rmse", 1.0)
        with pytest.raises(ModelRegistryError, match="no MLflow model"):
            register_model(run.info.run_id, MODEL)

    def test_invalid_stage(self):
        with pytest.raises(ModelRegistryError, match="Invalid stage"):
            transition_model_stage(MODEL, "1", "Prod")

    def test_champion_challenger(self, small_data):
        _, trainset, testset = small_data
        good = _train(trainset, testset, 5)
        first = register_run(good, MODEL)
        assert first["action"] == "registered"

        # Same run again -> unchanged
        assert register_run(good, MODEL)["action"] == "unchanged"

        # A clearly worse model is not promoted
        with mlflow.start_run() as run:
            mlflow.log_metric("rmse", 9.9)
        promote, reason = should_promote(9.9, MODEL)
        assert not promote and "Production" in reason
        skipped = register_run(run.info.run_id, MODEL)
        assert skipped["action"] == "skipped"
        assert get_production_model(MODEL)["run_id"] == good

    def test_register_best_model(self, small_data):
        _, trainset, testset = small_data
        for n in (2, 10):
            _train(trainset, testset, n)
        result = register_best_model("test-experiment", MODEL)
        assert result["action"] == "registered"
        assert result["version"] == "1"
        assert result["stage"] == "Production"
        assert len(compare_runs("test-experiment", top_n=5)) == 2

    def test_no_production_model(self):
        assert get_production_model("never-registered") is None


class TestExperiments:
    def test_make_run_name(self):
        name = make_run_name({"model_type": "knn", "k": 40,
                              "sim_options": {"name": "pearson", "user_based": True}})
        assert name == "knn_k=40_sim=pearson_user_based=True"

    def test_run_single_experiment_with_cv(self, small_data):
        data, trainset, testset = small_data
        result = run_single_experiment(
            trainset, testset, {"model_type": "svd", "n_factors": 5, "n_epochs": 5},
            experiment_name="test-tuning", data=data, cv_folds=2,
        )
        assert result["metrics"]["rmse"] > 0
        assert "cv_rmse_mean" in result["metrics"]
        assert result["metrics"]["train_time_sec"] is not None
        assert len(result["cv_rmse_folds"]) == 2
        # Over-/underfitting diagnosis is computed and logged to the same run
        m = result["metrics"]
        assert m["generalization_gap"] == pytest.approx(m["rmse"] - m["train_rmse"])
        logged = MlflowClient().get_run(result["run_id"]).data.metrics
        assert logged["train_rmse"] == pytest.approx(m["train_rmse"])

    def test_generate_report(self, small_data, tmp_path):
        data, trainset, testset = small_data
        results = [
            run_single_experiment(trainset, testset, cfg, "test-tuning", data=data, cv_folds=2)
            for cfg in ({"model_type": "baseline"},
                        {"model_type": "svd", "n_factors": 5, "n_epochs": 5})
        ]
        results.append({"config": {"model_type": "svd"}, "run_name": "svd_bad",
                        "error": "boom"})

        content = generate_experiment_report(results, str(tmp_path / "report.md"))

        assert "Total experiments: 3" in content
        assert "Failed: 1" in content
        assert "## Best Model" in content
        assert "| Train RMSE | Gap |" in content
        assert (tmp_path / "figures" / "rmse_by_experiment.png").exists()
        assert (tmp_path / "figures" / "rmse_vs_cost.png").exists()
        assert len(json.loads((tmp_path / "report.json").read_text())) == 3

        # The report can be rebuilt from the JSON without retraining
        from experiments.run_experiments import main
        assert main(["--report-only", "--report", str(tmp_path / "report.md")]) == 0


class TestPipelineCli:
    def test_cli_runs_pipeline(self, ratings_df, monkeypatch, capsys):
        import pipeline.run_pipeline as rp

        monkeypatch.setattr(rp, "load_ratings",
                            lambda: (ratings_df, {"data_hash": "x", "n_source_files": 1}))
        exit_code = rp.main(["--model-type", "svd", "--n-factors", "5", "--n-epochs", "5",
                             "--experiment-name", "test-experiment", "--register"])
        out = json.loads(capsys.readouterr().out)

        assert exit_code == 0
        assert out["status"] == "completed"
        assert out["registration"]["action"] == "registered"

    def test_cli_returns_1_on_pipeline_error(self, ratings_df, monkeypatch):
        import pipeline.run_pipeline as rp

        bad = ratings_df.copy()
        bad.loc[0, "rating"] = 42
        monkeypatch.setattr(rp, "load_ratings",
                            lambda: (bad, {"data_hash": "x", "n_source_files": 1}))
        assert rp.main(["--experiment-name", "test-experiment"]) == 1

    def test_build_model_params_for_knn(self):
        import argparse

        import pipeline.run_pipeline as rp

        args = argparse.Namespace(model_type="knn", n_factors=None, n_epochs=None,
                                  lr_all=None, reg_all=None, k=20, sim_name="pearson",
                                  item_based=True)
        assert rp.build_model_params(args) == {
            "k": 20, "sim_options": {"name": "pearson", "user_based": False}}
