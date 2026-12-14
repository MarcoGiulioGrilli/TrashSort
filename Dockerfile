# TrashSort: web app + REST API + DL component (MobileNetV2 fine-tuned on TrashNet, TFLite)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    MODEL_PATH=/app/model/trashsort_mobilenetv2.tflite \
    MODEL_VERSION=1.0 \
    CONFIDENCE_THRESHOLD=0.6

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY model ./model
COPY samples ./samples

RUN useradd --create-home trashsort && mkdir -p /data && chown trashsort /data \
    && chmod -R a+rX /app
USER trashsort
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
