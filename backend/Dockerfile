FROM python:3.11-slim

WORKDIR /app

# Build version - increment to force rebuild with new training data
# v3: Cloud-optimized build with better caching and health checks
ARG BUILD_VERSION=v4

# Set environment variables for Python optimization
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    # Reduce memory usage for ML frameworks
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    # PyTorch CPU optimization
    TORCH_NUM_THREADS=2

# Install system dependencies for Python packages that need compilation
# SHAP requires libgomp1, libgcc-s1, and g++ for C++ extensions
# Note: opencv-python-headless doesn't require GUI/OpenGL libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    libgcc-s1 \
    build-essential \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy requirements and install Python dependencies
# Using a multi-stage approach to leverage Docker layer caching
COPY requirements.txt .

# Install dependencies with increased pip timeout for cloud builds
RUN pip install --no-cache-dir --timeout 300 -r requirements.txt \
    && pip cache purge

# Copy application code. Model files are not baked into the image: the app
# downloads them from S3 at startup (see app/model/downloader.py).
COPY app/ ./app/
RUN mkdir -p /app/app/model /opt/models

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app && \
    chown -R appuser:appuser /opt/models

USER appuser

# Expose port
EXPOSE 8000

# Health check to ensure the application is responding
# start-period allows time for the first model download (~110 MB brain tumor model)
HEALTHCHECK --interval=30s --timeout=30s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Run the application
# Use PORT environment variable if set, otherwise default to 8000
# Add --log-level info for better debugging
# Increase timeout for large model loading
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --log-level info --timeout-keep-alive 120"]
