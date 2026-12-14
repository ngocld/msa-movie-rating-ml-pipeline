"""
Export the Production model for the Lab 1 API.

Downloads the pickled Surprise model of the current Production version
(alias "champion") from the MLflow Model Registry and writes it, with a
``metrics.json`` in the Lab 1 format, to a folder that the Lab 1 API mounts:

    python scripts/export_production_model.py --output ../../Lab01.1-AI/ddm501-lab1-starter/models
    # Lab 1: docker compose restart api   (it loads models/svd_model.pkl)

This closes the loop "weekly retraining -> registry -> serving".
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlflow.tracking import MlflowClient  # noqa: E402

from pipeline.config import MODELS_DIR, PRODUCTION_ALIAS, REGISTERED_MODEL_NAME  # noqa: E402
from pipeline.training import setup_mlflow  # noqa: E402


def export(output_dir: Path, model_name: str = REGISTERED_MODEL_NAME) -> Path:
    """Download the champion model to ``output_dir/svd_model.pkl`` (+ metrics.json)."""
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, PRODUCTION_ALIAS)
    run = client.get_run(version.run_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(client.download_artifacts(version.run_id, "model_pkl", tmp))
        pkl = next(local.glob("*.pkl"))
        target = output_dir / "svd_model.pkl"  # file name expected by the Lab 1 API
        shutil.copyfile(pkl, target)

    metrics = {
        "algorithm": run.data.params.get("model_type"),
        "registered_model": f"{model_name} v{version.version} ({PRODUCTION_ALIAS})",
        "mlflow_run_id": version.run_id,
        "hyperparameters": {k: v for k, v in run.data.params.items()
                            if k not in ("model_type", "data_hash")},
        "data_hash": run.data.params.get("data_hash"),
        "metrics": {
            "holdout_rmse": round(run.data.metrics.get("rmse", float("nan")), 4),
            "holdout_mae": round(run.data.metrics.get("mae", float("nan")), 4),
        },
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the Production model for Lab 1")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "production",
                        help="Target folder (default: models/production)")
    parser.add_argument("--model-name", default=REGISTERED_MODEL_NAME)
    args = parser.parse_args()

    try:
        setup_mlflow()
        path = export(args.output, args.model_name)
    except Exception as e:  # noqa: BLE001 - CLI boundary: report any failure cleanly
        print(f"ERROR: export failed: {e}")
        return 1
    print(f"Production model exported to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
