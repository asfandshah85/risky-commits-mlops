# Scoring API image: small, non-root, health-checked.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models/champion PREDICTION_LOG=/app/logs/predictions.jsonl

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt \
    && useradd --create-home appuser && mkdir -p /app/logs && chown appuser /app/logs

# Only what serving needs: code + the champion model chosen by the quality gate
COPY src/ src/
COPY serve/ serve/
COPY params.yaml .
COPY models/champion/ models/champion/

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
