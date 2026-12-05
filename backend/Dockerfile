FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch wheels first to keep image compact, then platform requirements
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY backend/requirements.txt /workspace/backend/requirements.txt
RUN pip install -r /workspace/backend/requirements.txt

COPY pyproject.toml /workspace/pyproject.toml
COPY README.md /workspace/README.md
COPY skin_cancer_pipeline /workspace/skin_cancer_pipeline
COPY models /workspace/models
COPY VIT /workspace/VIT
COPY ["skin cancer checker", "/workspace/skin cancer checker"]
COPY backend /workspace/backend

RUN pip install --no-deps -e /workspace && \
    chmod +x /workspace/backend/entrypoint.sh && \
    useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /workspace/backend/storage/artifacts && \
    chown -R appuser:appuser /workspace/backend

USER appuser
WORKDIR /workspace/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

ENTRYPOINT ["/workspace/backend/entrypoint.sh"]
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
