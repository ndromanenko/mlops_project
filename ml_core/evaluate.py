from math import isfinite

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
    for metrics in (candidate, champion):
        if metrics is not None and not all(isfinite(value) for value in metrics.values()):
            return "rejected", "некорректные метрики"

    problems = []
    if candidate["auto_accuracy"] < settings.PROMOTE_MIN_AUTO_ACCURACY:
        problems.append(f"точность авто-роутинга {candidate['auto_accuracy']:.3f}")

    if champion is not None:
        gain = candidate["macro_f1"] - champion["macro_f1"]
        if gain + 1e-12 < settings.PROMOTE_MIN_F1_GAIN:
            problems.append(f"прирост macro-F1 {gain:.4f} меньше {settings.PROMOTE_MIN_F1_GAIN}")
        for cls in CLASSES:
            drop = champion[class_key(cls)] - candidate[class_key(cls)]
            if drop > settings.PROMOTE_MAX_CLASS_F1_DROP + 1e-12:
                problems.append(f"F1 отдела {cls} упал на {drop:.3f}")
        drop = champion["coverage"] - candidate["coverage"]
        if drop > settings.PROMOTE_MAX_COVERAGE_DROP + 1e-12:
            problems.append(f"доля автоназначений упала на {drop:.3f}")

    if problems:
        return "rejected", "; ".join(problems)
    if champion is None:
        return "published", "первая модель"
    return "published", f"macro-F1 {candidate['macro_f1']:.4f} vs champion {champion['macro_f1']:.4f}"


def select_best(scores, champion):
    decisions = {}
    passed = []
    for model_type, metrics in scores.items():
        decision, reason = decide(metrics, champion)
        decisions[model_type] = {"decision": decision, "reason": reason}
        if decision == "published":
            passed.append(model_type)

    if not passed:
        return None, decisions

    winner = max(passed, key=lambda name: scores[name]["macro_f1"])
    for model_type in passed:
        if model_type != winner:
            reason = f"выбран {winner} с macro-F1 {scores[winner]['macro_f1']:.4f}"
            decisions[model_type] = {"decision": "rejected", "reason": reason}
    return winner, decisions


def compare_and_promote(ch, candidates, champion_version, champion, cycle_id):
    from ml_core import registry, storage

    scores = {name: candidate["candidate_metrics"] for name, candidate in candidates.items()}
    winner, decisions = select_best(scores, champion)

    if registry.champion_version() != champion_version:
        winner = None
        for name in candidates:
            decisions[name] = {"decision": "rejected", "reason": "champion изменился во время обучения"}

    if winner:
        registry.set_champion(candidates[winner]["version"])

    for name, candidate in candidates.items():
        candidate.update(decisions[name])
        candidate["model"] = name
        candidate["champion_version"] = champion_version
        candidate["champion_metrics"] = champion
        version = candidate["version"]
        registry.log_decision(version, cycle_id, candidate)
        storage.log_registry_decision(ch, candidate)
        log.info(f"{name} v{version} vs champion v{champion_version}: "
                 f"{candidate['decision']} ({candidate['reason']})")
    return winner
