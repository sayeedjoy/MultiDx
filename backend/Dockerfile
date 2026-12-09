# syntax=docker/dockerfile:1
#
# Layers are ordered from least to most frequently changed, so a code-only
# change rebuilds just the final COPY:
#   1. system packages + runtime user   (changes almost never)
#   2. PyTorch                          (requirements-torch.txt)
#   3. other Python packages            (requirements.txt)
#   4. application code                 (app/)
# Do not add ARGs or ENVs that change per build above step 4: Docker passes
# every ARG into all later RUN steps, so a new value re-runs all of them.

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    # Models download here, outside the code, so it can be a persistent volume.
    # MODEL_PATH is the ovarian file (it predates MODEL_DIR).
    MODEL_DIR=/opt/models \
    MODEL_PATH=/opt/models/ovarian.pkl \
    # Reduce memory usage for ML frameworks
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2

# Runtime libraries only. Every Python dependency ships a prebuilt Linux wheel
# (lime is pure Python), so no compiler is needed. libgomp1: OpenMP for
# torch/sklearn/xgboost; libglib2.0-0: OpenCV; curl: the HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Runtime user and writable model directories. Done before any COPY so this
# layer never reruns, and nothing needs a recursive chown afterwards.
RUN useradd -m -u 1000 appuser \
    && mkdir -p /opt/models \
    && chown -R appuser:appuser /app /opt/models

# Python dependencies. The pip cache lives in a BuildKit cache mount: it stays
# on the build host between builds but never enters the image, so when a
# requirements file changes, unchanged packages are not downloaded again.
COPY requirements-torch.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-torch.txt

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Application code, last because it changes most often. Model files are not
# baked in: the app downloads them from S3 into MODEL_DIR at startup.
COPY --chown=appuser:appuser app/ ./app/

# To keep model downloads across redeploys, mount a named volume at /opt/models
# (Dokploy: Advanced > Volumes). No VOLUME instruction here: without a configured
# mount it would leave an orphaned anonymous volume on disk after every deploy.

USER appuser

EXPOSE 8000

# start-period allows time for the first model downloads (~110 MB brain tumor model)
HEALTHCHECK --interval=30s --timeout=30s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# PORT defaults to 8000. keep-alive is raised for slow first requests while models load.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --log-level info --timeout-keep-alive 120"]
