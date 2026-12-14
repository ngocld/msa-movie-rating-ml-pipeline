"""
ML Pipeline for Movie Rating Prediction
DDM501 - Lab 2: ML Pipeline & Experiment Tracking

Stages (one module each):
    data_ingestion -> validation -> preprocessing -> training -> evaluation -> registry

Entry points:
    python -m pipeline.run_pipeline           full pipeline (CLI)
    python -m experiments.run_experiments     hyperparameter tuning + report
    dags/ml_training_dag.py                   weekly Airflow retraining
"""

__version__ = "1.0.0"
