# =============================================================================
# Airflow image with the ML pipeline dependencies
# DDM501 - Lab 2
#
# The official image does not contain scikit-surprise / mlflow, so a DAG task
# importing `pipeline.*` would fail with ModuleNotFoundError. Airflow is
# re-pinned in the same pip call so the extra packages cannot up/downgrade it.
# Python 3.10 = same interpreter as the local venv and the ml-pipeline image.
# =============================================================================
FROM apache/airflow:2.8.0-python3.10

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /tmp/requirements.txt \
    && pip check
