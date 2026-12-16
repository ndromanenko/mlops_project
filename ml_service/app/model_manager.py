import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app import metrics
from ml_core import settings
from ml_core.logger_config import get_logger

log = get_logger("model_manager")


@dataclass
class LoadedModel:
    pipeline: object
    version: str
    run_id: str
    classes: list
    metrics: dict
    loaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    algorithm: str = "unknown"


class MlflowSource:
    def champion_version(self):
        from ml_core import registry

        return registry.champion_version()

    def load(self, version):
        from ml_core import registry

        mv = registry.client.get_model_version(settings.MODEL_NAME, version)
        pipeline = registry.load(version)
        run = registry.client.get_run(mv.run_id)
        return LoadedModel(pipeline, version, mv.run_id, list(pipeline.classes_), run.data.metrics,
                           algorithm=run.data.params.get("model", "unknown"))


class ModelManager:
    def __init__(self, source):
        self.source = source
        self.model = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()

    @property
    def ready(self):
        return self.model is not None

    def refresh(self):
        with self.lock:
            try:
                version = self.source.champion_version()
                if version is None or (self.model and self.model.version == version):
                    return False
                new_model = self.source.load(version)
            except Exception:
                metrics.MODEL_RELOADS.labels(result="failed").inc()
                log.exception("Не удалось проверить или загрузить champion")
                return False

            if self.model:
                metrics.MODEL_ACTIVE.labels(version=self.model.version).set(0)
            log.info(f"Модель сменилась: {self.model.version if self.model else '-'} -> {version}")
            self.model = new_model
            metrics.MODEL_RELOADS.labels(result="swapped").inc()
            metrics.MODEL_ACTIVE.labels(version=version).set(1)
            metrics.MODEL_LOADED_AT.set(new_model.loaded_at.timestamp())
            return True

    def wait_until_ready(self):
        while not self.ready and not self.stop_event.is_set():
            self.refresh()
            self.stop_event.wait(5)

    def start_watcher(self, interval):
        def loop():
            while not self.stop_event.is_set():
                try:
                    self.refresh()
                except Exception:
                    log.exception("Ошибка при проверке champion")
                self.stop_event.wait(interval)

        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self.stop_event.set()

    def predict(self, tickets, source):
        model = self.model
        start = time.perf_counter()
        frame = pd.DataFrame({"subject": [t.get("subject") for t in tickets],
                              "body": [t.get("body") for t in tickets]})
        proba = model.pipeline.predict_proba(frame)
        elapsed = time.perf_counter() - start

        predictions = []
        for ticket, row in zip(tickets, proba):
            order = np.argsort(-row, kind="stable")
            queue = model.classes[order[0]]
            confidence = float(row[order[0]])
            predictions.append({
                "ticket_id": ticket.get("ticket_id") or str(uuid.uuid4()),
                "queue": queue,
                "confidence": confidence,
                "routed_to": queue if confidence >= settings.CONFIDENCE_THRESHOLD else settings.MANUAL_REVIEW,
                "top3": [{"queue": model.classes[i], "probability": float(row[i])} for i in order[:3]],
                "model_version": model.version,
                "created_at": datetime.now(timezone.utc),
                "latency_ms": elapsed * 1000 / len(tickets),
            })

        metrics.REQUESTS.labels(source=source).inc(len(predictions))
        metrics.LATENCY.labels(source=source).observe(elapsed)
        for p in predictions:
            route = "manual_review" if p["routed_to"] == settings.MANUAL_REVIEW else "auto"
            metrics.PREDICTIONS.labels(queue=p["queue"], model_version=model.version).inc()
            metrics.ROUTED.labels(route=route, model_version=model.version).inc()
            metrics.CONFIDENCE.labels(model_version=model.version).observe(p["confidence"])
        return predictions
