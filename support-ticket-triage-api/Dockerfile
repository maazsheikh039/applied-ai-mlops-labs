FROM python:3.12-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MODEL_DIR=/app/models
WORKDIR /app
COPY requirements-api.txt .
RUN pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-api.txt
COPY app.py ./
COPY models/ ./models/
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
