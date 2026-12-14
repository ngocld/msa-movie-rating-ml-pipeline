# =============================================================================
# ML pipeline image (runs the pipeline / experiments without a local venv)
# DDM501 - Lab 2
#
#   docker compose --profile pipeline run --rm ml-pipeline                       # pipeline
#   docker compose --profile pipeline run --rm ml-pipeline \
#       python -m experiments.run_experiments                                    # experiments
# =============================================================================
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first (layer cached until requirements.txt changes)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code (data / models / reports are mounted as volumes)
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser pipeline/ ./pipeline/
COPY --chown=appuser:appuser experiments/ ./experiments/
COPY --chown=appuser:appuser scripts/ ./scripts/
RUN mkdir -p data models artifacts reports && chown -R appuser:appuser /app
USER appuser

CMD ["python", "-m", "pipeline.run_pipeline", "--register"]
