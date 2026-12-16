import os

import requests

from ml_core import settings, storage
from ml_core.logger_config import get_logger

log = get_logger("cycle")

ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://ml_service:8000")


def check_retrain(force=False):
    from ml_core import retrain_policy

    return retrain_policy.check(storage.get_client(), force)


def train(trigger="scheduled", model_type=settings.RETRAIN_MODEL):
    from ml_core.train import build_training_frame, train_candidate

    labeled = storage.fetch_labeled_tickets(storage.get_client(), settings.TRAIN_MAX_ROWS)
    return train_candidate(build_training_frame(labeled), trigger, model_type)


def promote(version):
    from ml_core.evaluate import compare_and_promote

    return compare_and_promote(version, storage.get_client())


def notify_service():
    response = requests.post(f"{ML_SERVICE_URL}/model/reload", timeout=60)
    log.info(f"ml_service: {response.json()}")
    return response.json()


def run_cycle(force=False, model_type=settings.RETRAIN_MODEL):
    decision = check_retrain(force)
    if not decision["retrain"]:
        return {"decision": decision, "result": "skipped"}
    candidate = train("manual" if force else "auto", model_type)
    result = promote(candidate["version"])
    if result["decision"] == "published":
        notify_service()
    return {"decision": decision, "result": result["decision"], "version": candidate["version"],
            "model": model_type, "reason": result["reason"]}
