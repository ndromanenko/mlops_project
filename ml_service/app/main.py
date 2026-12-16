import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.model_manager import MlflowSource, ModelManager
from app.schemas import BatchIn, BatchOut, FeedbackIn, HistoryItem, ModelInfo, PredictionOut, ReloadOut, TicketIn
from ml_core import settings
from ml_core.logger_config import setup_logger

MODEL_POLL_SECONDS = float(os.getenv("MODEL_POLL_SECONDS", 30))
ENABLE_KAFKA = os.getenv("ENABLE_KAFKA", "true") == "true"


def create_app(manager=None, publisher=None, enable_kafka=ENABLE_KAFKA):
    @asynccontextmanager
    async def lifespan(app):
        setup_logger()
        app.state.manager = manager or ModelManager(MlflowSource())
        app.state.publisher = publisher
        if enable_kafka:
            from app.kafka_worker import PredictionPublisher, TicketConsumer

            app.state.publisher = PredictionPublisher()
            TicketConsumer(app.state.manager, app.state.publisher).start()
        app.state.manager.start_watcher(MODEL_POLL_SECONDS)
        yield
        app.state.manager.stop()
        if app.state.publisher:
            app.state.publisher.close()

    app = FastAPI(title="Ticket Routing ML Service", version="1.0.0", lifespan=lifespan)

    def get_manager():
        if not app.state.manager.ready:
            raise HTTPException(503, "Модель ещё не загружена")
        return app.state.manager

    def predict_tickets(tickets):
        raw = [t.model_dump() for t in tickets]
        predictions = get_manager().predict(raw, "api")
        if app.state.publisher:
            for ticket, prediction in zip(raw, predictions):
                app.state.publisher.publish(prediction, "api", ticket)
        return predictions

    @app.get("/", include_in_schema=False)
    def operator_ui():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/history", response_model=list[HistoryItem])
    def history(limit: int = Query(50, ge=1, le=100)):
        from ml_core.storage import get_client

        try:
            client = get_client()
            try:
                result = client.query(
                    """
                    SELECT p.ticket_id, p.queue, p.confidence, p.routed_to,
                           p.model_version, p.created_at, nullIf(f.true_queue, '') AS true_queue
                    FROM (
                        SELECT ticket_id, queue, confidence, routed_to, model_version, created_at
                        FROM predictions ORDER BY created_at DESC LIMIT {limit:UInt32}
                    ) AS p
                    LEFT JOIN (SELECT ticket_id, true_queue FROM feedback FINAL) AS f
                        ON p.ticket_id = f.ticket_id
                    ORDER BY p.created_at DESC
                    """,
                    parameters={"limit": limit},
                )
                return [dict(zip(result.column_names, row)) for row in result.result_rows]
            finally:
                client.close()
        except Exception as exc:
            raise HTTPException(503, "History is unavailable") from exc

    @app.post("/feedback")
    def feedback(item: FeedbackIn):
        if item.true_queue not in get_manager().model.classes:
            raise HTTPException(422, "Unknown queue")
        if not app.state.publisher:
            raise HTTPException(503, "Kafka feedback is unavailable")
        try:
            app.state.publisher.publish_feedback(item.ticket_id, item.true_queue, datetime.now(timezone.utc))
        except Exception as exc:
            raise HTTPException(503, "Feedback was not acknowledged by Kafka") from exc
        return {"status": "acknowledged"}

    @app.post("/predict", response_model=PredictionOut)
    def predict(ticket: TicketIn):
        return predict_tickets([ticket])[0]

    @app.post("/predict/batch", response_model=BatchOut)
    def predict_batch(batch: BatchIn):
        return {"predictions": predict_tickets(batch.tickets)}

    @app.get("/model", response_model=ModelInfo)
    def model_info():
        model = get_manager().model
        return {
            "name": settings.MODEL_NAME,
            "algorithm": model.algorithm,
            "version": model.version,
            "run_id": model.run_id,
            "loaded_at": model.loaded_at,
            "classes": model.classes,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "metrics": model.metrics,
        }

    @app.post("/model/reload", response_model=ReloadOut)
    def reload_model():
        changed = app.state.manager.refresh()
        return {"changed": changed, "version": get_manager().model.version}

    @app.get("/classes")
    def classes():
        return get_manager().model.classes

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": get_manager().model.version}

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
