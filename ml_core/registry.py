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


def last_training_time():
    versions = client.search_model_versions(f"name='{settings.MODEL_NAME}'")
    if not versions:
        return None
    ts = max(v.creation_timestamp for v in versions)
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
