FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BANKCARD_DETECTOR_MODE=auto \
    BANKCARD_USE_TTA=1 \
    BANKCARD_LUHN_AUTOCORRECT=1

WORKDIR /app

# OpenCV headless minimal runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Lightweight ONNX Runtime stack (~250MB image vs ~2.5GB full TensorFlow)
COPY requirements-onnx.txt .
RUN pip install --no-cache-dir -r requirements-onnx.txt

COPY app ./app
COPY models ./models

RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
