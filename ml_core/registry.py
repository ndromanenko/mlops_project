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
    except MlflowException:
        return None


def champion_version():
    mv = champion()
    return mv.version if mv else None


def load(version):
    return mlflow.sklearn.load_model(f"models:/{settings.MODEL_NAME}/{version}")


def set_champion(version):
    client.set_registered_model_alias(settings.MODEL_NAME, settings.CHAMPION_ALIAS, version)


def last_training_time():
    versions = client.search_model_versions(f"name='{settings.MODEL_NAME}'")
    if not versions:
        return None
    ts = max(v.creation_timestamp for v in versions)
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
