# syntax=docker/dockerfile:1
#
# Stages (build one with --target; the default is the last one, "runtime"):
#   convert  one-time job: converts the 8 pinned models to CTranslate2 int8
#            into /models (has torch; used by the compose "convert" service)
#   runtime  the API without torch; reads the converted models from /models,
#            mounted read-only from a volume (the default, used by compose)
#   baked    runtime with the int8 models copied in, for hosts that run a
#            single container without compose or volumes (needs network
#            access at build time to download the models)

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/data/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODELS_DIR=/models
# Non-root user. /models and /data/huggingface are created owned by it, so a
# new named volume mounted there starts out writable by the convert job.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app \
 && mkdir -p /models /data/huggingface \
 && chown app:app /models /data/huggingface
WORKDIR /app


FROM base AS convert
COPY requirements-convert.txt .
RUN pip install --require-hashes -r requirements-convert.txt
COPY app ./app
USER app
# Safe to rerun: models that are already converted and verified are skipped.
ENTRYPOINT ["python", "-m", "app.convert_models"]


# Build-time conversion for the baked image (not a VOLUME path here, so the
# files written by RUN are kept in the layer). The Hugging Face downloads go
# to a BuildKit cache mount: they are not in the image, and a build that
# fails part-way (e.g. a network error) reuses them on the next attempt.
FROM convert AS models
RUN --mount=type=cache,target=/data/huggingface,uid=10001,gid=10001 \
    python -m app.convert_models


FROM base AS runtime-base
COPY requirements.txt .
RUN pip install --require-hashes -r requirements.txt
COPY app ./app
USER app
# The runtime never downloads anything: it serves the converted models only.
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
# /ready is 503 until startup checks pass and PRELOAD_MODELS have loaded.
# Measured on a laptop CPU: all 8 models loaded in 4.2-11.8 s (see README);
# the start period leaves a wide margin for slower hosts and disks, and
# --start-interval makes the container healthy within 2 s of being ready.
# Failed checks during the start period do not count.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --start-interval=2s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM runtime-base AS baked
# Owned by root: the app user can read the models but not change them.
COPY --from=models /models /models
ENV PRELOAD_MODELS=all


FROM runtime-base AS runtime
