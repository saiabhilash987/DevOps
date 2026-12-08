FROM python:3.12-slim

ARG TF_PACKAGE=tensorflow-cpu>=2.18.0,<2.22.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/alzheimer_final_99.keras \
    APP_ENV=production \
    MODEL_VERSION=1.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN sed "s|^tensorflow>=.*|${TF_PACKAGE}|" requirements.txt > /tmp/requirements-docker.txt \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt \
    && rm -f /tmp/requirements-docker.txt

COPY src/ ./src/
COPY code/app.py code/train.py ./code/
COPY configs/ ./configs/
COPY assets/ ./assets/
COPY infra/start.sh /app/start.sh

RUN pip install --no-cache-dir --no-deps -e . \
    && sed -i 's/\r$//' /app/start.sh \
    && chmod +x /app/start.sh \
    && mkdir -p /app/models \
    && chmod -R a+rX /app \
    && chmod -R a+rwX /app/models

EXPOSE 8000 8501 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["/app/start.sh"]
