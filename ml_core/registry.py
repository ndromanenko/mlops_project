from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml_core import settings

mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
client = MlflowClient()


def champion():
    try:
        return client.get_model_version_by_alias(settings.MODEL_NAME, settings.CHAMPION_ALIAS)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        # в MLflow 3.18 отсутствие алиаса и отсутствие модели имеют разные коды
        missing_alias = f"Registered model alias {settings.CHAMPION_ALIAS} not found"
        if exc.error_code == "INVALID_PARAMETER_VALUE" and missing_alias in str(exc):
            return None
        raise


def champion_version():
    mv = champion()
    return str(mv.version) if mv else None


def load(version):
    return mlflow.sklearn.load_model(f"models:/{settings.MODEL_NAME}/{version}")


def set_champion(version):
    client.set_registered_model_alias(settings.MODEL_NAME, settings.CHAMPION_ALIAS, version)


def log_decision(version, cycle_id, candidate):
    tags = {
        "algorithm": candidate["model"],
        "cycle_id": cycle_id,
        "champion_version": candidate["champion_version"] or "",
        "decision_reason": candidate["reason"],
        "decision": candidate["decision"],
    }
    for key, value in tags.items():
        client.set_model_version_tag(settings.MODEL_NAME, version, key, value)
    if candidate["champion_metrics"]:
        metrics = {f"champion_{k}": v for k, v in candidate["champion_metrics"].items()}
        mlflow.log_metrics(metrics, run_id=candidate["run_id"])


def last_training_time():
    versions = client.search_model_versions(f"name='{settings.MODEL_NAME}'")
    times = []
    for version in versions:
        if not version.tags.get("decision"):
            continue
        if "cycle_id" in version.tags:
            times.append(datetime.fromisoformat(version.tags["cycle_id"]))
        else:
            times.append(datetime.fromtimestamp(version.creation_timestamp / 1000, tz=timezone.utc))
    return max(times, default=None)
