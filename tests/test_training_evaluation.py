"""Tests for training (MLflow logging, reproducibility) and evaluation."""

import mlflow
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from pipeline.evaluation import (
    calculate_additional_metrics,
    cross_validate_config,
    evaluate_model,
)
from pipeline.exceptions import (
    MLflowConnectionError,
    ModelEvaluationError,
    ModelTrainingError,
)
from pipeline.training import (
    build_model,
    check_mlflow_connection,
    get_model_class,
    list_available_models,
    setup_mlflow,
    train_model,
    train_with_config,
)


def _runs():
    exp = mlflow.get_experiment_by_name("test-experiment")
    return MlflowClient().search_runs([exp.experiment_id])


class TestModelCreation:
    @pytest.mark.parametrize("model_type", ["svd", "nmf", "knn", "knn_baseline", "baseline"])
    def test_every_model_type_builds(self, model_type):
        assert build_model(model_type) is not None

    def test_get_model_class_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            get_model_class("xgboost")

    def test_invalid_hyperparameter_raises(self):
        with pytest.raises(ModelTrainingError, match="Invalid hyperparameters"):
            build_model("svd", not_a_param=1)

    def test_list_models(self):
        assert {"svd", "nmf", "knn"} <= set(list_available_models())


class TestTraining:
    def test_train_model_logs_params_metrics_artifacts(self, small_data):
        _, trainset, _ = small_data
        model, run_id = train_model(
            trainset, "knn", run_name="t", k=10,
            sim_options={"name": "cosine", "user_based": True},
            extra_params={"data_hash": "abc"},
            json_artifacts={"data/report.json": {"ok": True}},
        )
        run = MlflowClient().get_run(run_id)

        assert run.info.status == "FINISHED"
        assert run.data.params["model_type"] == "knn"
        assert run.data.params["k"] == "10"
        assert run.data.params["sim_options.name"] == "cosine"
        assert run.data.params["data_hash"] == "abc"
        assert "train_time_sec" in run.data.metrics
        assert run.data.tags["model_type"] == "knn"
        artifacts = {a.path for a in MlflowClient().list_artifacts(run_id)}
        assert {"model", "model_pkl", "config", "data"} <= artifacts

    def test_training_is_reproducible(self, small_data):
        _, trainset, testset = small_data
        m1, _ = train_model(trainset, "svd", n_factors=5, n_epochs=5)
        m2, _ = train_model(trainset, "svd", n_factors=5, n_epochs=5)
        p1 = [p.est for p in m1.test(testset)]
        p2 = [p.est for p in m2.test(testset)]
        assert p1 == p2

    def test_seed_is_logged(self, small_data):
        _, trainset, _ = small_data
        _, run_id = train_model(trainset, "nmf", n_factors=5, n_epochs=5)
        assert MlflowClient().get_run(run_id).data.params["random_state"] == "42"

    def test_invalid_config_creates_no_run(self, small_data):
        _, trainset, _ = small_data
        with pytest.raises(ModelTrainingError):
            train_model(trainset, "svd", n_factorz=5)
        with pytest.raises(ModelTrainingError):
            train_model(trainset, "unknown")
        assert len(_runs()) == 0

    def test_failed_fit_marks_run_failed(self):
        with pytest.raises(ModelTrainingError):
            train_model(trainset=None, model_type="svd", n_factors=5)
        run = _runs()[0]
        assert run.info.status == "FAILED"
        assert "error" in run.data.tags

    def test_train_with_config_does_not_mutate(self, small_data):
        _, trainset, _ = small_data
        config = {"model_type": "baseline"}
        train_with_config(trainset, config)
        assert config == {"model_type": "baseline"}
        with pytest.raises(ModelTrainingError):
            train_with_config(trainset, {"n_factors": 5})

    def test_logged_pyfunc_model_predicts(self, small_data):
        _, trainset, _ = small_data
        _, run_id = train_model(trainset, "svd", n_factors=5, n_epochs=5)
        model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
        preds = model.predict(pd.DataFrame({"user_id": ["1", "unknown"], "item_id": ["1", "1"]}))
        assert len(preds) == 2
        assert all(1.0 <= p <= 5.0 for p in preds)


class TestMlflowSetup:
    def test_setup_uses_env_uri(self, mlflow_tmp):
        experiment_id = setup_mlflow(experiment_name="created-by-setup")
        assert mlflow.get_tracking_uri() == mlflow_tmp
        assert experiment_id is not None

    def test_unreachable_server_raises(self):
        with pytest.raises(MLflowConnectionError, match="Cannot reach MLflow"):
            check_mlflow_connection("http://127.0.0.1:9", retries=1, timeout=0.5)


class TestEvaluation:
    def test_evaluate_logs_metrics_and_plots(self, small_data):
        _, trainset, testset = small_data
        model, run_id = train_model(trainset, "svd", n_factors=5, n_epochs=5)

        metrics = evaluate_model(model, testset, run_id)

        assert {"rmse", "mae", "mse", "coverage", "predict_time_sec"} <= set(metrics)
        assert metrics["mse"] == pytest.approx(metrics["rmse"] ** 2)
        run = MlflowClient().get_run(run_id)
        assert run.data.metrics["rmse"] == pytest.approx(metrics["rmse"])
        plots = {a.path for a in MlflowClient().list_artifacts(run_id, "plots")}
        assert plots == {"plots/prediction_distribution.png", "plots/error_by_rating.png"}

    def test_evaluate_without_mlflow(self, small_data):
        _, trainset, testset = small_data
        model = build_model("baseline")
        model.fit(trainset)
        metrics = evaluate_model(model, testset, run_id=None, log_to_mlflow=False)
        assert metrics["rmse"] > 0

    def test_empty_testset_raises(self):
        with pytest.raises(ModelEvaluationError):
            evaluate_model(object(), [], "run")

    def test_missing_run_id_raises(self, small_data):
        _, _, testset = small_data
        with pytest.raises(ModelEvaluationError, match="run_id"):
            evaluate_model(object(), testset, None)

    def test_additional_metrics(self):
        from surprise import Prediction

        preds = [Prediction("u", "i", 4.0, 3.5, {"was_impossible": False}),
                 Prediction("u", "j", 2.0, 3.0, {"was_impossible": True})]
        m = calculate_additional_metrics(preds)
        assert m["mse"] == pytest.approx((0.25 + 1.0) / 2)
        assert m["coverage"] == 0.5
        assert m["within_0_5"] == 0.5
        assert m["mape"] == pytest.approx((0.5 / 4 + 1 / 2) / 2 * 100)

    def test_cross_validation_is_reproducible(self, small_data):
        data, _, _ = small_data
        cv1 = cross_validate_config(data, "svd", {"n_factors": 5, "n_epochs": 5}, n_folds=3)
        cv2 = cross_validate_config(data, "svd", {"n_factors": 5, "n_epochs": 5}, n_folds=3)
        assert cv1 == cv2
        assert len(cv1["cv_rmse_folds"]) == 3
        with pytest.raises(ValueError):
            cross_validate_config(data, "svd", {}, n_folds=1)
