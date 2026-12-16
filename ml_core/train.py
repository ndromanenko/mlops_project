import json
import time

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split

from ml_core import settings
from ml_core.evaluate import confusion_frame, score_model
from ml_core.logger_config import get_logger
from ml_core.model import build_pipeline

log = get_logger("train")

COLUMNS = ["ticket_id", "subject", "body", "language", "queue"]


def build_training_frame(labeled=None):
    seed = pd.read_parquet(settings.SEED_PATH)[COLUMNS]
    df = pd.concat([labeled[COLUMNS], seed]) if labeled is not None else seed
    df = df.drop_duplicates("ticket_id")
    return df.head(settings.TRAIN_MAX_ROWS).reset_index(drop=True)


def split_training_frame(df):
    return train_test_split(df, test_size=settings.VAL_SIZE, stratify=df["queue"],
                            random_state=settings.RANDOM_STATE)


def fit_pipeline(train_df, model_type):
    pipeline = build_pipeline(model_type)
    start = time.perf_counter()
    pipeline.fit(train_df[["subject", "body"]], train_df["queue"])
    return pipeline, time.perf_counter() - start


def train_candidate(df, trigger, model_type="logreg"):
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT)
    test_df = pd.read_parquet(settings.TEST_PATH)
    train_df, val_df = split_training_frame(df)

    pipeline, fit_seconds = fit_pipeline(train_df, model_type)
    val_metrics = score_model(pipeline, val_df)
    test_metrics = score_model(pipeline, test_df)

    with mlflow.start_run(run_name=f"train-{trigger}-{model_type}") as run:
        params = {
            "model": f"tfidf_{model_type}",
            "tfidf_max_features": settings.TFIDF_MAX_FEATURES,
            "tfidf_features": len(pipeline.named_steps["tfidf"].vocabulary_),
            "split_seed": settings.RANDOM_STATE,
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        }
        for name, value in pipeline.named_steps["clf"].get_params().items():
            if value is not None:
                params[f"clf_{name}"] = value
        mlflow.log_params(params)
        mlflow.log_metric("fit_seconds", fit_seconds)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.set_tags({
            "trigger": trigger,
            "train_label_dist": json.dumps(df["queue"].value_counts(normalize=True).to_dict()),
            "train_languages": ",".join(sorted(df["language"].unique())),
        })
        mlflow.log_text(confusion_frame(pipeline, test_df).to_csv(), "confusion_matrix_test.csv")
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=df[["subject", "body"]].head(3).fillna(""),
            registered_model_name=settings.MODEL_NAME,
            serialization_format="cloudpickle",
        )

    version = str(info.registered_model_version)
    log.info(f"Обучена v{version} ({model_type}): {len(train_df)} строк, "
             f"test macro-F1 {test_metrics['macro_f1']:.4f}")
    return {"version": version, "run_id": run.info.run_id, "test_metrics": test_metrics}
