import json
import time
from zlib import crc32

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split

from ml_core import settings
from ml_core.evaluate import confusion_frame, score_model
from ml_core.features import texts_from_frame
from ml_core.logger_config import get_logger
from ml_core.model import build_pipeline

log = get_logger("train")

COLUMNS = ["ticket_id", "subject", "body", "language", "queue"]


def load_seed():
    seed = pd.read_parquet(settings.SEED_PATH)[COLUMNS].copy()
    seed["text"] = texts_from_frame(seed)
    return seed.drop_duplicates("ticket_id").drop_duplicates("text").reset_index(drop=True)


def build_training_frame():
    return load_seed()[COLUMNS]


def split_training_frame(df):
    return train_test_split(df, test_size=settings.VAL_SIZE, stratify=df["queue"],
                            random_state=settings.RANDOM_STATE)


def split_retrain_data(labeled, fresh_since=None):
    seed = load_seed()
    train, val = split_training_frame(seed[COLUMNS])
    if labeled.empty:
        return train, val if fresh_since is None else val.iloc[:0]

    stream = labeled.copy()
    stream["text"] = texts_from_frame(stream)
    if fresh_since is not None:
        stream["first_seen"] = pd.to_datetime(stream["created_at"], utc=True)
        stream["first_seen"] = stream.groupby("text")["first_seen"].transform("min")
    stream = stream.drop_duplicates("ticket_id").drop_duplicates("text")
    stream = stream[~stream["ticket_id"].isin(seed["ticket_id"])]
    stream = stream[~stream["text"].isin(seed["text"])]
    buckets = stream["text"].map(lambda text: crc32(text.encode()) % 100)
    holdout = buckets < settings.VAL_SIZE * 100
    train = pd.concat([stream.loc[~holdout, COLUMNS], train], ignore_index=True)

    recent = stream.loc[holdout]
    if fresh_since is not None:
        recent = recent[recent["first_seen"] > fresh_since]
    recent = recent[COLUMNS].head(settings.MONITOR_WINDOW)
    if fresh_since is None and len(recent) < settings.MIN_WINDOW:
        recent = pd.concat([recent, val.head(settings.MIN_WINDOW - len(recent))])
    return train.head(settings.TRAIN_MAX_ROWS), recent.reset_index(drop=True)


def fit_pipeline(train_df, model_type):
    pipeline = build_pipeline(model_type)
    start = time.perf_counter()
    pipeline.fit(train_df[["subject", "body"]], train_df["queue"])
    return pipeline, time.perf_counter() - start


def train_candidate(train_df, val_df, trigger, model_type, cycle_id):
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=f"train-{trigger}-{model_type}") as run:
        mlflow.set_tags({
            "trigger": trigger,
            "cycle_id": cycle_id,
            "train_label_dist": json.dumps(train_df["queue"].value_counts(normalize=True).to_dict()),
            "train_languages": ",".join(sorted(train_df["language"].unique())),
            "val_languages": json.dumps(val_df["language"].value_counts().to_dict()),
        })
        pipeline, fit_seconds = fit_pipeline(train_df, model_type)
        val_metrics = score_model(pipeline, val_df)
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
        mlflow.log_text(confusion_frame(pipeline, val_df).to_csv(), "confusion_matrix_val.csv")
        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=train_df[["subject", "body"]].head(3).fillna(""),
            registered_model_name=settings.MODEL_NAME,
            serialization_format="cloudpickle",
        )

    version = str(info.registered_model_version)
    log.info(f"Обучена v{version} ({model_type}): {len(train_df)} строк, val macro-F1 {val_metrics['macro_f1']:.4f}")
    return {"version": version, "run_id": run.info.run_id, "train_rows": len(train_df),
            "candidate_metrics": val_metrics}
