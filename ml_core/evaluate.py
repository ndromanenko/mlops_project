import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ml_core import settings
from ml_core.features import CLASSES
from ml_core.logger_config import get_logger

log = get_logger("evaluate")


def class_key(name):
    return "f1_" + name.lower().replace(" ", "_")


def score_model(pipeline, df):
    proba = pipeline.predict_proba(df[["subject", "body"]])
    pred = pipeline.classes_[proba.argmax(axis=1)]
    auto = proba.max(axis=1) >= settings.CONFIDENCE_THRESHOLD
    y = df["queue"].to_numpy()

    result = {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=CLASSES, zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "coverage": auto.mean(),
        "manual_share": 1 - auto.mean(),
        "auto_accuracy": (pred[auto] == y[auto]).mean() if auto.any() else 0.0,
    }
    for cls, value in zip(CLASSES, f1_score(y, pred, average=None, labels=CLASSES, zero_division=0)):
        result[class_key(cls)] = value
    for lang in df["language"].unique():
        mask = (df["language"] == lang).to_numpy()
        result[f"accuracy_{lang}"] = accuracy_score(y[mask], pred[mask])
    return {k: float(v) for k, v in result.items()}


def confusion_frame(pipeline, df):
    # CatBoost возвращает метки в виде столбца (n, 1)
    pred = pipeline.predict(df[["subject", "body"]]).reshape(-1)
    matrix = confusion_matrix(df["queue"], pred, labels=CLASSES)
    return pd.DataFrame(matrix, index=CLASSES, columns=CLASSES)


def decide(candidate, champion):
    if champion is None:
        return "published", "первая модель"

    problems = []
    if candidate["macro_f1"] < champion["macro_f1"] - settings.PROMOTE_F1_TOLERANCE:
        problems.append(f"macro-F1 {candidate['macro_f1']:.4f} хуже champion {champion['macro_f1']:.4f}")
    for cls in CLASSES:
        drop = champion[class_key(cls)] - candidate[class_key(cls)]
        if drop > settings.PROMOTE_MAX_CLASS_F1_DROP:
            problems.append(f"F1 отдела {cls} упал на {drop:.3f}")
    if candidate["auto_accuracy"] < settings.PROMOTE_MIN_AUTO_ACCURACY:
        problems.append(f"точность авто-роутинга {candidate['auto_accuracy']:.3f}")

    if problems:
        return "rejected", "; ".join(problems)
    return "published", f"macro-F1 {candidate['macro_f1']:.4f} vs champion {champion['macro_f1']:.4f}"


def compare_and_promote(version, ch):
    from ml_core import registry

    test_df = pd.read_parquet(settings.TEST_PATH)
    candidate = score_model(registry.load(version), test_df)
    champion_version = registry.champion_version()
    champion = score_model(registry.load(champion_version), test_df) if champion_version else None
    decision, reason = decide(candidate, champion)

    run_id = registry.client.get_model_version(settings.MODEL_NAME, version).run_id
    registry.client.set_model_version_tag(settings.MODEL_NAME, version, "decision", decision)
    registry.client.set_model_version_tag(settings.MODEL_NAME, version, "decision_reason", reason)
    if decision == "published":
        registry.set_champion(version)
    log.info(f"v{version} vs champion v{champion_version}: {decision} ({reason})")

    result = {
        "version": version,
        "run_id": run_id,
        "train_rows": int(registry.client.get_run(run_id).data.params["train_rows"]),
        "candidate_metrics": candidate,
        "champion_version": champion_version,
        "champion_metrics": champion,
        "decision": decision,
        "reason": reason,
    }
    from ml_core.storage import log_registry_decision

    log_registry_decision(ch, result)
    return result
