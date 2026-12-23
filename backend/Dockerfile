# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Hugging Face model cache. Mount a volume here so models survive restarts.
    HF_HOME=/data/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

# Unprivileged user. The cache directory is created and owned by that user in
# the image, so a new named volume mounted there inherits the ownership and
# the app can write to it.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app \
 && mkdir -p /data/huggingface \
 && chown -R app:app /data

WORKDIR /app

# requirements.txt is a hash-pinned lock file (generated from pyproject.toml).
# It points pip at the CPU-only PyTorch index itself.
COPY requirements.txt .
RUN pip install --require-hashes -r requirements.txt

# Application code stays owned by root: the app user can run it, not change it.
COPY app ./app

USER app
VOLUME ["/data/huggingface"]
EXPOSE 8000

# Healthy = ready to take traffic (startup checks passed). Models load lazily,
# so the first request per language pair is still slow.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
