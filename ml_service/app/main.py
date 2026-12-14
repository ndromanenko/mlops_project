import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.model_manager import MlflowSource, ModelManager
from app.schemas import BatchIn, BatchOut, ModelInfo, PredictionOut, ReloadOut, TicketIn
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
