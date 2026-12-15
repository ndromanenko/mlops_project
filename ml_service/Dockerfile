FROM python:3.12-slim AS ml-service
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app:/app/ml_service PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data LOG_DIR=/app/logs
WORKDIR /app
COPY ml_service/pyproject.toml ml_service/uv.lock ./
RUN uv sync --no-cache --frozen --no-dev --no-install-project
COPY ml_core ./ml_core
COPY scripts ./scripts
COPY data/seed.parquet data/test.parquet ./data/
COPY ml_service/app ./ml_service/app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=30 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/ml_service"]

FROM ml-service AS airflow
ENV PATH="/opt/airflow-venv/bin:$PATH" \
    AIRFLOW_HOME=/opt/airflow \
    AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__WEBSERVER__WORKERS=1
RUN uv venv /opt/airflow-venv && \
    uv pip install --no-cache --python /opt/airflow-venv/bin/python \
      --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt \
      apache-airflow==2.10.5
COPY airflow/dags /opt/ticket-routing-dags
ENV AIRFLOW__CORE__DAGS_FOLDER=/opt/ticket-routing-dags
HEALTHCHECK NONE
CMD ["/opt/airflow-venv/bin/airflow", "standalone"]

FROM ml-service AS runtime
