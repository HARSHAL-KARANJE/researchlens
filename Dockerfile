# ResearchLens API and worker image (one image, two commands).
#
#   docker build -t researchlens-api .
#   api:     uvicorn api.main:app --host 0.0.0.0 --port 8000
#   worker:  celery -A src.workers.celery_app worker --loglevel=INFO --concurrency=1
#
# Why it is built this way:
#   - two stages: compilers stay in the build stage, the runtime image only gets the wheels
#   - CPU-only PyTorch from the PyTorch index: the default wheel pulls CUDA (several GB)
#   - runs as an unprivileged user; data and the model cache live in volumes
#   - model weights are NOT baked in: they download once into the hf-cache volume

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install -r requirements.txt

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/opt/venv/bin:$PATH \
    HF_HOME=/home/app/.cache/huggingface
# libgl / libglib: OpenCV inside the local OCR engine; curl: the healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app config ./config
COPY --chown=app:app src ./src
COPY --chown=app:app api ./api
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app alembic.ini main.py ./
RUN mkdir -p /app/data /home/app/.cache/huggingface && chown -R app:app /app/data /home/app/.cache
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health/live || exit 1
# --no-proxy-headers: the app reads X-Forwarded-For itself, and only from TRUSTED_PROXIES
# (letting uvicorn trust every proxy would let a client choose its own IP for rate limits)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
