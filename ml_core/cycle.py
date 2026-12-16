import os
from datetime import datetime, timezone

import requests

from ml_core import settings, storage
from ml_core.logger_config import get_logger
from ml_core.model import MODEL_TYPES

log = get_logger("cycle")

ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://ml_service:8000")


def check_retrain(force=False):
    from ml_core import retrain_policy

    return retrain_policy.check(storage.get_client(), force)


def train_and_select(ch, trigger, model_type):
    from ml_core import registry
    from ml_core.evaluate import compare_and_promote, score_model
    from ml_core.train import build_training_frame, split_retrain_data, split_training_frame, train_candidate

    cycle_id = datetime.now(timezone.utc).isoformat()
    champion = registry.champion()
    version = str(champion.version) if champion else None
    if trigger == "bootstrap":
        if champion:
            return {"result": "skipped", "reason": "champion уже есть"}
        train_df, val_df = split_training_frame(build_training_frame())
    else:
        fresh_since = None
        if champion:
            run = registry.client.get_run(champion.run_id)
            if not run.data.tags.get("cycle_id") and run.data.tags.get("trigger") != "bootstrap":
                fresh_since = datetime.fromtimestamp(champion.creation_timestamp / 1000, tz=timezone.utc)
        labeled = storage.fetch_labeled_tickets(ch, settings.TRAIN_MAX_ROWS)
        train_df, val_df = split_retrain_data(labeled, fresh_since)
        if fresh_since and len(val_df) < settings.MIN_WINDOW:
            return {"result": "skipped", "reason": f"мало свежих данных для проверки ({len(val_df)})"}

    baseline = score_model(registry.load(version), val_df) if version else None
    models = MODEL_TYPES if model_type == "auto" else (model_type,)
    candidates = {}
    for name in models:
        candidates[name] = train_candidate(train_df, val_df, trigger, name, cycle_id)

    winner = compare_and_promote(ch, candidates, version, baseline, cycle_id)
    return {
        "cycle_id": cycle_id,
        "result": "published" if winner else "rejected",
        "model": winner,
        "version": candidates[winner]["version"] if winner else None,
        "previous_version": version,
        "candidates": candidates,
    }


def notify_service():
    response = requests.post(f"{ML_SERVICE_URL}/model/reload", timeout=60)
    response.raise_for_status()
    log.info(f"ml_service: {response.json()}")
    return response.json()


def run_cycle(force=False, model_type=settings.RETRAIN_MODEL):
    decision = check_retrain(force)
    if not decision["retrain"]:
        return {"decision": decision, "result": "skipped"}
    result = train_and_select(storage.get_client(), "manual" if force else "auto", model_type)
    result["decision"] = decision
    if result["result"] == "published":
        notify_service()
    return result
