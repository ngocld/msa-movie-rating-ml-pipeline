# Lab 2: ML Pipeline & Experiment Tracking

Reproducible ML pipeline for the **movie rating prediction** system of Lab 1, with
**MLflow** experiment tracking + Model Registry and **Apache Airflow** weekly retraining.

| | |
|---|---|
| Course | DDM501 - Lab 2 (team lab) |
| Dataset | MovieLens 100K (100,000 ratings, 943 users, 1,682 movies) |
| Models | SVD, NMF, KNN (KNNBasic / KNNBaseline), Baseline (biases only) |
| Stack | Python 3.10 · scikit-surprise 1.1.5 · MLflow 2.9.2 · Airflow 2.8.0 · Docker Compose |

**Deliverables:** pipeline code ([pipeline/](pipeline/)) · MLflow setup ([docker-compose.yml](docker-compose.yml)) ·
Airflow DAG ([dags/ml_training_dag.py](dags/ml_training_dag.py)) ·
**experiment report ([reports/EXPERIMENT_REPORT.md](reports/EXPERIMENT_REPORT.md))** ·
**screenshots ([docs/screenshots/](docs/screenshots/))** · this README.

---

## Contents

1. [Architecture](#1-architecture)
2. [Grading rubric map](#2-grading-rubric-map)
3. [Project structure](#3-project-structure)
4. [Quick start (Docker)](#4-quick-start-docker)
5. [Local development (venv)](#5-local-development-venv)
6. [Running the pipeline](#6-running-the-pipeline)
7. [Experiments & report](#7-experiments--report)
8. [MLflow tracking & Model Registry](#8-mlflow-tracking--model-registry)
9. [Airflow orchestration](#9-airflow-orchestration)
10. [Reproducibility](#10-reproducibility)
11. [Error handling](#11-error-handling)
12. [Testing & CI](#12-testing--ci)
13. [Fixes to the starter code](#13-fixes-to-the-starter-code)
14. [Troubleshooting](#14-troubleshooting)
15. [Team & work split](#15-team--work-split)

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph Data
        A[data/ml-100k/u.data] --> I
        N[data/new_ratings/*.csv<br/>weekly new ratings] --> I
    end
    subgraph Pipeline["pipeline/ (same code for CLI, experiments, Airflow)"]
        I[1 Ingestion<br/>+ data_hash] --> V[2 Validation<br/>schema / quality]
        V --> P[3 Preprocessing<br/>clean, split, features]
        P --> T[4 Training<br/>seeded model]
        T --> E[5 Evaluation<br/>metrics + plots]
        E --> R[6 Registry<br/>champion / challenger]
    end
    T -- params, tags, model --> M[(MLflow server :5000<br/>SQLite + artifact proxy)]
    E -- metrics, plots, report --> M
    R -- versions, stages, alias --> M
    AF[Airflow :8080<br/>weekly DAG] -- runs --> Pipeline
    X[experiments/run_experiments.py<br/>15 configs + 5-fold CV] -- runs --> Pipeline
    M -- models:/movie-rating-model@champion --> L[Lab 1 API<br/>scripts/export_production_model.py]
```

Pipeline stages (section 2.1 of the lab) and where they live:

| Stage | Module | What it does |
|---|---|---|
| Data Ingestion | [pipeline/data_ingestion.py](pipeline/data_ingestion.py) | Reads `u.data` + new ratings files, downloads MovieLens once if missing (no interactive prompt), SHA-256 fingerprint of the data |
| Data Validation | [pipeline/validation.py](pipeline/validation.py) | Schema, volume, nulls, numeric type, rating range, duplicates → errors stop the pipeline |
| Data Preprocessing | [pipeline/preprocessing.py](pipeline/preprocessing.py) | Cleaning (nulls, duplicates → keep latest), train/test checks |
| Feature Engineering | [pipeline/preprocessing.py](pipeline/preprocessing.py) | Collaborative filtering learns its own latent features from the user-item matrix; we compute matrix sparsity, user activity, item popularity (logged as artifacts) |
| Model Training | [pipeline/training.py](pipeline/training.py) | 5 model types, validated hyperparameters, fixed seed, MLflow logging |
| Model Evaluation | [pipeline/evaluation.py](pipeline/evaluation.py) | RMSE, MAE, MSE, MAPE, coverage, accuracy within ±0.5/±1, 2 plots, k-fold CV |
| Model Registry | [pipeline/registry.py](pipeline/registry.py) | Best run → registered version → `Production` stage + `champion` alias, only if better |

## 2. Grading rubric map

| Criteria | Where to look |
|---|---|
| **Modular structure (10%)** | One module per stage (table above); shared code in [utils.py](pipeline/utils.py) / [exceptions.py](pipeline/exceptions.py); the CLI ([run_pipeline.py](pipeline/run_pipeline.py)), the experiment runner and the DAG reuse the same functions |
| **Reproducible execution (10%)** | [Section 10](#10-reproducibility): seeds, deterministic split/folds, pinned versions, data hash + library versions logged, Docker images; tested by `test_training_is_reproducible` |
| **Error handling (8%)** | [Section 11](#11-error-handling): typed exceptions per stage, validation gate, hyperparameter-name check, MLflow connection check, failed runs marked `FAILED`, Airflow retries / fail-fast; [Section 13](#13-fixes-to-the-starter-code): problems found in the starter and their fixes |
| **Code quality (7%)** | Type hints, docstrings, logging, `ruff` lint clean, **86 tests**, 86% coverage, GitHub Actions CI |
| **MLflow setup (8%)** | [docker-compose.yml](docker-compose.yml): tracking server + SQLite backend + artifact proxy; `setup_mlflow()` with connection check |
| **Parameters logged (5%)** | model type, every hyperparameter (flattened), `random_state`, data hash, split settings, CV folds |
| **Metrics logged (5%)** | rmse, mae, mse, mape, coverage, within_0_5, within_1, mean_error, train/predict time, cv_rmse/mae mean/std + per fold, train_rmse + generalization_gap (overfitting diagnosis) |
| **Artifacts logged (4%)** | MLflow pyfunc model, pickled model, 2 plots, evaluation report, config, data validation & preprocessing reports |
| **Model registry (3%)** | `movie-rating-model`: versions, `Production`/`Archived` stages, `champion` alias, description & tags |
| **DAG structure (8%)** | 9 tasks, branch + quality gate, [dags/ml_training_dag.py](dags/ml_training_dag.py) |
| **Tasks execute properly (7%)** | Screenshots of successful runs; per-run work folder; XCom only for metadata |
| **Schedule configured (5%)** | `0 0 * * 0` (every Sunday), `catchup=False`, `max_active_runs=1` |
| **Experiment report (10%)** | [reports/EXPERIMENT_REPORT.md](reports/EXPERIMENT_REPORT.md) - 15 experiments, CV, charts, analysis, recommendation |
| **README (5%)** | this file |
| **Code documentation (5%)** | Module + function docstrings (args / returns / raises) everywhere |

## 3. Project structure

```
ddm501-lab2-starter/
├── pipeline/                    # ML pipeline package (one module per stage)
│   ├── config.py                # all settings (env-overridable), experiment grid
│   ├── data_ingestion.py        # load ratings, download, data hash, split
│   ├── validation.py            # data validation (schema / quality)
│   ├── preprocessing.py         # cleaning, train/test checks, feature statistics
│   ├── training.py              # MLflow setup, model factory, train_model()
│   ├── evaluation.py            # evaluate_model(), extra metrics, plots, CV
│   ├── registry.py              # find best run, register, stages, champion/challenger
│   ├── mlflow_model.py          # MLflow pyfunc wrapper for Surprise models
│   ├── run_pipeline.py          # CLI: full pipeline
│   ├── exceptions.py            # typed errors per stage
│   └── utils.py                 # seeding, hashing, serialization helpers
├── experiments/run_experiments.py   # hyperparameter tuning + report generator
├── dags/ml_training_dag.py      # Airflow DAG (weekly retraining)
├── scripts/
│   ├── setup_mlflow.py          # check MLflow installation / connection
│   ├── download_data.py         # download MovieLens 100K
│   ├── check_dag.py             # DAG structure check (inside the Airflow image)
│   └── export_production_model.py   # champion model -> Lab 1 API format
├── tests/                       # pytest (synthetic data + real data + DAG)
├── reports/                     # EXPERIMENT_REPORT.md, auto results, figures
├── docs/screenshots/            # MLflow + Airflow UI screenshots
├── docker/airflow.Dockerfile    # Airflow image + pipeline dependencies
├── Dockerfile                   # ml-pipeline image
├── docker-compose.yml           # MLflow, Postgres, Airflow (init/webserver/scheduler), ml-pipeline
├── requirements.txt / requirements-dev.txt
├── pyproject.toml / pytest.ini  # ruff, coverage, pytest settings
└── .github/workflows/ci.yml     # lint, tests, Docker build, DAG check, e2e run
```

## 4. Quick start (Docker)

Requirements: Docker Desktop / Docker Engine with Compose v2 (≈ 4 GB RAM free).

```bash
cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env
# optional: put a Fernet key in .env (command in the file); Linux: AIRFLOW_UID=$(id -u)

docker compose up -d --build    # first build ≈ 3-5 min
docker compose ps               # mlflow-server, airflow-* -> (healthy)
```

| Service | URL | Login |
|---|---|---|
| MLflow UI | http://localhost:5000 | - |
| Airflow UI | http://localhost:8080 | `admin` / `admin` (from `.env`) |

Run the experiments **inside Docker** (no local Python needed):

```bash
docker compose --profile pipeline run --rm ml-pipeline python -m experiments.run_experiments
docker compose --profile pipeline run --rm ml-pipeline          # one pipeline run + register
```

Then in Airflow: unpause `movie_rating_training` and click **Trigger DAG** (details in [section 9](#9-airflow-orchestration)).

Stop: `docker compose down` (keeps MLflow/Postgres data) · `docker compose down -v` (deletes everything).

## 5. Local development (venv)

Python **3.10** is the reference version (same as Lab 1 and the Docker images;
`scikit-surprise` has no wheels for very recent Python versions).

```bash
# Windows (PowerShell)
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
# Linux / macOS
python3.10 -m venv venv && source venv/bin/activate

pip install -r requirements-dev.txt
python scripts/download_data.py          # or let the pipeline download it
```

MLflow server: use the Docker one (`docker compose up -d mlflow`) or a local one:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --port 5000
python scripts/setup_mlflow.py           # checks installation + connection + logging
```

The tracking URI defaults to `http://localhost:5000`; override with
`MLFLOW_TRACKING_URI` (e.g. `sqlite:///mlflow.db` to work without a server).
Airflow is only run in Docker (it does not support Windows natively).

## 6. Running the pipeline

```bash
python -m pipeline.run_pipeline                                  # default SVD
python -m pipeline.run_pipeline --model-type svd --n-factors 100 --n-epochs 30 --lr-all 0.01 --reg-all 0.1 --register
python -m pipeline.run_pipeline --model-type knn --k 40 --sim-name pearson
python -m pipeline.run_pipeline --model-type knn --k 40 --sim-name msd --item-based
python -m pipeline.run_pipeline --help
```

Stages print `[Stage n/6]`; the command prints a JSON summary (run id, metrics,
registration result) and exits with code `1` on any pipeline error.
Each stage can also be run alone, e.g. `python -m pipeline.data_ingestion`,
`python -m pipeline.preprocessing`, `python -m pipeline.registry`.

Configuration (all in [pipeline/config.py](pipeline/config.py), overridable by environment variable):

| Variable | Default | Meaning |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server / store |
| `MLFLOW_EXPERIMENT_NAME` | `movie-rating-prediction` | experiment of pipeline / Airflow runs |
| `MLFLOW_TUNING_EXPERIMENT_NAME` | `hyperparameter-tuning` | experiment of the tuning study |
| `RATINGS_FILE` / `NEW_DATA_DIR` | `data/ml-100k/u.data` / `data/new_ratings` | input data |
| `ALLOW_DOWNLOAD` | `true` | download MovieLens if the file is missing |
| `CV_FOLDS` | `5` | CV folds per tuning experiment (0 = off) |
| `RMSE_THRESHOLD` | `1.0` | quality gate for registration |
| `PROMOTION_TOLERANCE` | `0.0` | allowed RMSE degradation vs Production |

## 7. Experiments & report

```bash
python -m experiments.run_experiments                 # 15 configs, 5-fold CV, registers the best
python -m experiments.run_experiments --cv-folds 0    # faster: hold-out only
python -m experiments.run_experiments --limit 3 --no-register   # smoke test
```

- Grid: [pipeline/config.py](pipeline/config.py) `EXPERIMENT_CONFIGS` - baseline, 6 SVD, 3 NMF, 5 KNN
  (one hyperparameter changed at a time).
- Same data hash, same 80/20 split and same 5 CV folds for every run → results are comparable.
- CV runs on the **training split only** (`trainset_to_dataset`), so the hold-out test set is never seen during CV and the two estimates are independent.
- Output: [reports/experiment_results.md](reports/experiment_results.md) (auto table),
  [reports/experiment_results.json](reports/experiment_results.json) (raw results),
  [reports/figures/](reports/figures/) (charts) and the analysed report
  **[reports/EXPERIMENT_REPORT.md](reports/EXPERIMENT_REPORT.md)**.

## 8. MLflow tracking & Model Registry

**Server** ([docker-compose.yml](docker-compose.yml)): `mlflow server` with a SQLite backend store
(runs, params, metrics, registry) and `--artifacts-destination` + `--serve-artifacts`: clients upload
artifacts over HTTP (`mlflow-artifacts:/`), so runs logged from the host, from the ml-pipeline
container and from Airflow all store their artifacts on the server. Data lives in the named volumes
`mlflow_db` and `mlflow_artifacts`.

**Logged for every run**

| Type | Content |
|---|---|
| Parameters | `model_type`, all hyperparameters (`n_factors`, `lr_all`, `k`, `sim_options.name`, …), `random_state`, `data_hash`, `test_size`, `split_random_state`, `n_train_ratings`, `n_test_ratings`, `cv_folds`, `cv_scope` |
| Metrics | `rmse`, `mae`, `mse`, `mape`, `coverage`, `within_0_5`, `within_1`, `mean_error`, `n_predictions`, `train_time_sec`, `predict_time_sec`, `cv_rmse_mean/std`, `cv_mae_mean/std`, `cv_fold_rmse` / `cv_fold_mae` (one step per fold); for tuning runs also `train_rmse` and `generalization_gap` (hold-out − train RMSE: over- vs underfitting) |
| Artifacts | `model/` (MLflow pyfunc model + signature + input example + requirements), `model_pkl/` (Surprise pickle, Lab 1 format), `plots/prediction_distribution.png`, `plots/error_by_rating.png`, `evaluation/evaluation_report.txt`, `evaluation/metrics.json`, `config/model_config.json`, `data/validation_report.json`, `data/preprocessing_report.json` |
| Tags | `model_type`, `model_family`, `pipeline_trigger` (manual / docker / airflow), Airflow run id, Python/Surprise/MLflow/NumPy versions, git commit (automatic) |

**Using the UI** (screenshots in [docs/screenshots/](docs/screenshots/)): select runs → **Compare**
(side-by-side params/metrics, parallel coordinates, scatter of a parameter vs a metric);
click the `rmse` column header to **sort**; **Chart view** for parameter-vs-metric charts;
open a run → **Artifacts** to preview and **download** plots and models.

**Model Registry** - model `movie-rating-model`:

- `register_best_model()` picks the best FINISHED run by RMSE, registers it, moves it to
  **Production** (previous version → **Archived**) and sets the alias **`champion`**.
- **Champion / challenger:** a run is promoted only if its RMSE ≤ the current Production RMSE
  (`PROMOTION_TOLERANCE`), so a bad retraining never replaces a better model.
- Load it anywhere:

```python
import mlflow, pandas as pd
mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.pyfunc.load_model("models:/movie-rating-model@champion")   # or .../Production
model.predict(pd.DataFrame({"user_id": ["196"], "item_id": ["242"]}))
```

- Serve it with the Lab 1 API: `python scripts/export_production_model.py --output <lab1>/models`.

## 9. Airflow orchestration

DAG `movie_rating_training` ([dags/ml_training_dag.py](dags/ml_training_dag.py)):

```mermaid
flowchart LR
    load_data --> validate_data --> preprocess_data --> train_model --> evaluate_model --> decide_registration
    decide_registration -->|RMSE < threshold and ≤ Production| register_model --> cleanup
    decide_registration -->|otherwise| skip_registration --> cleanup
```

| Setting | Value |
|---|---|
| Schedule | `0 0 * * 0` - every Sunday 00:00 (weekly retraining) |
| Start date / catchup | 2024-01-01 / `False` (no back-fill) |
| Concurrency | `max_active_runs=1`, `dagrun_timeout=2h`, task `execution_timeout=30min` |
| Retries | 1 retry after 5 min (transient errors: MLflow/network); data validation errors fail immediately (`AirflowFailException`) |
| Data between tasks | pickles in a per-run folder `/opt/airflow/work/<run_id>` (removed by `cleanup`); XCom carries only small metadata (paths, run id, metrics, reports) |
| Params | `model_config` (default = best tuned config), `rmse_threshold` |

**Run it:** Airflow UI → toggle `movie_rating_training` on → ▶ **Trigger DAG**, or
**Trigger DAG w/ config** with e.g. `{"model_config": {"model_type": "knn", "k": 40, "sim_options": {"name": "pearson_baseline", "user_based": false}}}`.
CLI / REST alternatives:

```bash
docker compose exec airflow-scheduler airflow dags unpause movie_rating_training
docker compose exec airflow-scheduler airflow dags trigger movie_rating_training
curl -u admin:admin -X POST http://localhost:8080/api/v1/dags/movie_rating_training/dagRuns \
     -H "Content-Type: application/json" -d '{"conf": {}}'
```

**Weekly retraining with new data:** drop CSV files with a header `user_id,item_id,rating[,timestamp]`
into `data/new_ratings/`. The next run appends them, the data hash changes (visible in MLflow), the
model is retrained, evaluated and promoted only if it passes the quality gate.

**Verified runs** (Docker stack, Airflow 2.8.0; see the screenshots below):

| DAG run | What it shows | Result |
|---|---|---|
| `scheduled__2026-12-06` | weekly scheduled run with the production config | RMSE 0.9126 ≤ Production → `register_model` → **v2 Production**, v1 Archived |
| `manual__2026-12-15T16:45:37` | manual retraining with default params | RMSE 0.9126 ≤ Production → **v3 Production / `champion`**, v2 Archived |
| `manual__knn_user_cosine_demo` | Trigger w/ config: user-based KNN | RMSE 1.0194 ≥ threshold 1.0 → `skip_registration` |
| `manual__new_data_week_01` | 300 new ratings in `data/new_ratings/` | 100,300 rows, new `data_hash`; RMSE 0.9132 > 0.9126 → not promoted |
| `manual__bad_data_demo` | CSV with a missing rating and a rating of 9 | `validate_data` **failed immediately** (no retry); downstream `upstream_failed`, no model trained |

`cleanup` uses `none_failed_min_one_success`, so it runs after either branch but intentionally
**not** after a failure: the run's work folder is kept for debugging.

### Screenshots

All images are in [docs/screenshots/](docs/screenshots/).

| # | MLflow | # | Airflow |
|---|---|---|---|
| 01 | [Runs sorted by RMSE, with params/metrics columns](docs/screenshots/01_mlflow_runs_sorted_by_rmse.png) | 10 | [DAG list](docs/screenshots/10_airflow_dags_list.png) |
| 02 | [Compare top-5 runs (params / metrics / tags)](docs/screenshots/02_mlflow_compare_top5_runs.png) | 11 | [Grid view: 4 runs, success and failed](docs/screenshots/11_airflow_grid_runs.png) |
| 03 | [Parallel coordinates: SVD hyperparameters vs RMSE](docs/screenshots/03_mlflow_svd_params_vs_rmse.png) | 12 | [Graph: run that registered the model](docs/screenshots/12_airflow_graph_register.png) |
| 04 | [Chart view (metrics across runs)](docs/screenshots/04_mlflow_chart_view.png) | 13 | [Graph: skip_registration branch](docs/screenshots/13_airflow_graph_skip_registration.png) |
| 05 | [Best run details](docs/screenshots/05_mlflow_best_run_details.png) | 14 | [Graph: data validation failure](docs/screenshots/14_airflow_graph_validation_failed.png) |
| 06 | [Run artifacts (model, model_pkl, plots …)](docs/screenshots/06_mlflow_run_artifacts.png) | 15 | [DAG details / run summary](docs/screenshots/15_airflow_dag_details.png) |
| 07 | [Model Registry: v3 Production, v1-v2 Archived](docs/screenshots/07_mlflow_model_registry.png) | 16 | [Trigger with config (Params)](docs/screenshots/16_airflow_trigger_with_config.png) |
| 08 | [Model version 3 (tags, schema, source run)](docs/screenshots/08_mlflow_model_version_production.png) | | |
| 09 | [Runs logged by Airflow (`movie-rating-prediction`)](docs/screenshots/09_mlflow_airflow_triggered_runs.png) | | |

![MLflow runs sorted by RMSE](docs/screenshots/01_mlflow_runs_sorted_by_rmse.png)
![Airflow graph of a successful run](docs/screenshots/12_airflow_graph_register.png)

## 10. Reproducibility

- **Seeds:** `RANDOM_STATE = 42` → train/test split, CV folds, SVD/NMF initialisation
  (`random_state` passed explicitly - the starter did not, so every run differed), Python/NumPy RNGs.
- **Deterministic data:** cleaning keeps the original row order; the SHA-256 `data_hash` of the input
  files is logged with every run → two runs with the same hash + params give the same RMSE
  (verified: identical RMSE over repeated runs; test `test_training_is_reproducible`).
- **Pinned environment:** exact versions in [requirements.txt](requirements.txt), Python 3.10 in every
  image, library versions logged as run tags, the MLflow model stores its own `requirements.txt`.
- **No hidden state:** no interactive download prompt, all settings in `config.py` / env vars,
  one command per step (sections 4-7), the whole stack in Docker Compose.

## 11. Error handling

| Situation | Behaviour |
|---|---|
| Dataset missing | downloaded once; if download fails/disabled → `DataIngestionError` with a fix hint |
| Bad data (missing columns, nulls, rating out of range, too few rows) | `DataValidationError`; pipeline / DAG stops before training (Airflow: no retry) |
| Duplicate ratings | warning + cleaning keeps the latest rating |
| Unknown model type / invalid hyperparameter, including a typo in a name (`n_factor`, `kk`) or in a `sim_options` / `bsl_options` key that Surprise would silently ignore | `ModelTrainingError` **before** an MLflow run is created, listing the allowed names |
| Exception during training | MLflow run marked `FAILED` with an `error` tag, `ModelTrainingError` raised |
| Empty test set / missing run id | `ModelEvaluationError` |
| MLflow server down | `MLflowConnectionError` after 3 quick retries (instead of ~1 min of retries + stack trace) |
| Run without model artifact / invalid stage | `ModelRegistryError` |
| New model worse than Production | registration **skipped**, reason logged |
| One experiment fails | recorded as failed in the report, the other experiments continue |
| CLI | exit code `1` + readable message on `PipelineError` |
| Airflow tasks | 1 retry, 30 min timeout, missing intermediate file → explicit failure |

## 12. Testing & CI

```bash
pytest                       # 82 tests locally; the 4 DAG tests need Airflow (skipped here)
pytest -m "not slow"         # skip the end-to-end test on real data
pytest --cov=pipeline --cov=experiments   # coverage (86%)
ruff check .                 # lint
docker compose exec airflow-scheduler python /opt/airflow/scripts/check_dag.py   # DAG check
```

Tests use a temporary SQLite MLflow store (no server needed) and synthetic data, plus the
starter tests on the real dataset. [CI](.github/workflows/ci.yml): lint → tests (coverage ≥ 80%) →
Docker build → stack up → DAG check inside the Airflow image → end-to-end pipeline run in Docker.

## 13. Fixes to the starter code

Problems found in the provided starter, and how this project fixes them:

| Problem in the starter | Fix |
|---|---|
| `scikit-surprise==1.1.3` has no prebuilt wheel and needs a C compiler to install | `scikit-surprise==1.1.5`, which ships wheels ([requirements.txt](requirements.txt)) |
| `apache-airflow==2.8.0` is pinned next to `sqlalchemy==2.0.23`, but Airflow 2.8 needs SQLAlchemy < 2.0 | Airflow runs only in its Docker image ([docker/airflow.Dockerfile](docker/airflow.Dockerfile)); the local requirements do not install it |
| `Dataset.load_builtin()` asks "[Y/n]" on stdin, so it hangs or fails in Airflow, Docker and CI | MovieLens is downloaded once by [data_ingestion.py](pipeline/data_ingestion.py), with no prompt |
| SVD / NMF were created without `random_state`, so two runs of the same config gave different RMSE | `random_state=42` is passed to every seeded algorithm (see [Reproducibility](#10-reproducibility)) |
| `KNNBasic` / `KNNBaseline` accept `**kwargs` and silently ignore unknown hyperparameters; unknown `sim_options` / `bsl_options` keys are ignored too, so a typo trains a different model with no error | Hyperparameter names and option keys are checked against the model before the MLflow run starts (`validate_hyperparameters()` in [training.py](pipeline/training.py)) |
| The training hint logs the pickle at the run root, but the registry registers `runs:/<id>/model` | The model is logged as an MLflow pyfunc model under `model/` (the pickle stays in `model_pkl/`) |
| The experiment runner writes to `hyperparameter-tuning`, but its `compare_runs()` call reads the default experiment `movie-rating-prediction` | The experiment name is passed explicitly (`MLFLOW_TUNING_EXPERIMENT_NAME`) |
| MLflow `--default-artifact-root /mlflow/mlruns` makes clients outside the container write artifacts to their own disk | `--artifacts-destination` + `--serve-artifacts`: artifacts are uploaded through the server |
| Bind-mounting `./mlflow.db`: if the file does not exist yet, Docker creates a directory and SQLite fails | Named volumes `mlflow_db` and `mlflow_artifacts` |
| The stock `apache/airflow:2.8.0` image has no `mlflow` or `scikit-surprise`, so every task fails on import | Custom Airflow image ([docker/airflow.Dockerfile](docker/airflow.Dockerfile)) |
| `AIRFLOW__CORE__FERNET_KEY=your-fernet-key-here` is not a valid Fernet key | Read from `AIRFLOW_FERNET_KEY` in `.env` ([.env.example](.env.example)) |
| `airflow db init`, `DummyOperator` and `schedule_interval` are deprecated in Airflow 2.8 | `airflow db migrate`, `EmptyOperator`, `schedule` |
| Every DAG run uses the same `/tmp/airflow_ml_pipeline` folder, so two runs overwrite each other's files | One work folder per DAG run, plus `max_active_runs=1` |
| `.gitignore` ignores `*.png` and `experiment_report.md`, which are deliverables | Those patterns removed; the report, charts and screenshots are committed |

## 14. Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach MLflow at http://localhost:5000` | `docker compose up -d mlflow`, or set `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` |
| `pip install` fails on scikit-surprise | use Python 3.10 (`py -3.10 -m venv venv`) |
| Airflow UI shows no DAG | `docker compose exec airflow-scheduler airflow dags list-import-errors` |
| DAG never runs | it is paused at creation: toggle it on (or `airflow dags unpause ...`) |
| Port 5000/8080 in use | change the left side of `ports:` in docker-compose.yml |
| Permission denied on `logs/` (Linux) | set `AIRFLOW_UID=$(id -u)` in `.env` |
| Start from scratch | `docker compose down -v` then `docker compose up -d --build` |

## 15. Team & work split

| Member | Responsibility |
|---|---|
| Member 1 | Pipeline modules (ingestion, validation, preprocessing), reproducibility, tests |
| Member 2 | MLflow tracking (training / evaluation logging), Model Registry, experiments |
| Member 3 | Airflow DAG, Docker Compose, CI |
| Member 4 | Experiment report analysis, README, screenshots |

*(Replace with the real names of the team members.)*
