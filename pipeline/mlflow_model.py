"""
MLflow ``pyfunc`` wrapper for Surprise models.

Logging the model as an MLflow Model (instead of only a raw ``.pkl`` file)
gives it a standard interface: once it is registered, any consumer can load
a version from the Model Registry and predict without knowing Surprise:

    model = mlflow.pyfunc.load_model("models:/movie-rating-model/Production")
    model.predict(pd.DataFrame({"user_id": ["196"], "item_id": ["242"]}))

This module must stay importable without ``pipeline.config`` (it is copied
into the model artifact via ``code_path`` and imported when the model loads).
"""

import pickle
from typing import Any, Optional

import mlflow.pyfunc
import numpy as np
import pandas as pd

MIN_RATING = 1.0
MAX_RATING = 5.0


class SurpriseRatingModel(mlflow.pyfunc.PythonModel):
    """Predict ratings for (user_id, item_id) pairs with a pickled Surprise model."""

    def load_context(self, context: Any) -> None:
        """Load the pickled Surprise model from the model's artifacts."""
        with open(context.artifacts["surprise_model"], "rb") as f:
            self.model = pickle.load(f)

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: Optional[dict] = None
    ) -> np.ndarray:
        """
        Predict ratings.

        Args:
            context: MLflow context (unused, required by the interface)
            model_input: DataFrame with ``user_id`` and ``item_id`` columns
            params: Unused, required by the interface

        Returns:
            Array of predicted ratings clipped to [1.0, 5.0]
        """
        missing = {"user_id", "item_id"} - set(model_input.columns)
        if missing:
            raise ValueError(f"model_input is missing columns: {sorted(missing)}")
        estimates = [
            self.model.predict(str(uid), str(iid)).est
            for uid, iid in zip(model_input["user_id"], model_input["item_id"], strict=False)
        ]
        return np.clip(np.asarray(estimates, dtype=float), MIN_RATING, MAX_RATING)
