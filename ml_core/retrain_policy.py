import json
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from ml_core import settings
from ml_core.features import CLASSES, texts_from_frame
from ml_core.logger_config import get_logger

log = get_logger("retrain_policy")


def psi(expected, actual):
    e = np.array([max(expected.get(c, 0), 1e-4) for c in CLASSES])
    a = np.array([max(actual.get(c, 0), 1e-4) for c in CLASSES])
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def oov_share(pipeline, df):
    tfidf = pipeline.named_steps["tfidf"]
    tokenize = tfidf.build_tokenizer()
    tokens = [t for text in texts_from_frame(df) for t in tokenize(text)]
    unknown = sum(t not in tfidf.vocabulary_ for t in tokens)
    return unknown / max(len(tokens), 1)


def should_retrain(stats, force=False):
    if stats["champion_version"] is None:
        return True, ["нет champion-модели"]

    reasons = []
    if force:
        reasons.append("B6: ручной запуск")
    if stats["labeled_window_size"] >= settings.MIN_WINDOW:
        if stats["online_accuracy"] < stats["baseline_accuracy"] - settings.ACCURACY_DROP_TOLERANCE:
            reasons.append(f"B1: online accuracy {stats['online_accuracy']:.3f}")
    if stats["window_size"] >= settings.MIN_WINDOW:
        if stats["manual_share"] > stats["baseline_manual_share"] + settings.MANUAL_SHARE_MARGIN:
            reasons.append(f"B2: доля manual_review {stats['manual_share']:.3f}")
        if stats["psi"] > settings.PSI_MAX:
            reasons.append(f"B3: PSI классов {stats['psi']:.3f}")
        if stats["oov_share"] > settings.OOV_SHARE_MAX:
            reasons.append(f"B4: доля слов вне словаря {stats['oov_share']:.3f}")
        if stats["new_language_share"] > settings.NEW_LANGUAGE_SHARE_MAX:
            reasons.append(f"B4: доля нового языка {stats['new_language_share']:.3f}")
    if stats["model_age_hours"] > settings.MAX_MODEL_AGE_HOURS:
        reasons.append(f"B5: возраст модели {stats['model_age_hours']:.1f} ч")

    if stats["new_labels"] < settings.MIN_NEW_LABELS and not force:
        return False, [f"A: мало новых меток ({stats['new_labels']})"] + reasons
    return bool(reasons), reasons


def collect_stats(ch):
    from ml_core import registry, storage

    champion = registry.champion()
    stats = {
        "champion_version": champion.version if champion else None,
        "new_labels": storage.count_labels_since(ch, registry.last_training_time()),
        "window_size": 0,
        "labeled_window_size": 0,
        "online_accuracy": None,
        "online_macro_f1": None,
        "manual_share": None,
        "psi": None,
        "oov_share": None,
        "new_language_share": None,
        "model_age_hours": 0.0,
    }
    if champion is None:
        return stats

    run = registry.client.get_run(champion.run_id)
    created = datetime.fromtimestamp(champion.creation_timestamp / 1000, tz=timezone.utc)
    stats["model_age_hours"] = (datetime.now(timezone.utc) - created).total_seconds() / 3600
    prefix = "val" if run.data.tags.get("cycle_id") else "test"
    stats["baseline_accuracy"] = run.data.metrics[f"{prefix}_accuracy"]
    stats["baseline_manual_share"] = run.data.metrics[f"{prefix}_manual_share"]

    labeled = storage.fetch_recent_labeled(ch, champion.version, settings.MONITOR_WINDOW)
    stats["labeled_window_size"] = len(labeled)
    if len(labeled):
        stats["online_accuracy"] = accuracy_score(labeled["true_queue"], labeled["queue"])
        stats["online_macro_f1"] = f1_score(labeled["true_queue"], labeled["queue"], average="macro",
                                            labels=CLASSES, zero_division=0)

    recent = storage.fetch_recent_predictions(ch, champion.version, settings.MONITOR_WINDOW)
    stats["window_size"] = len(recent)
    if len(recent):
        train_dist = json.loads(run.data.tags["train_label_dist"])
        train_langs = run.data.tags["train_languages"].split(",")
        known_lang = recent[recent["language"] != ""]
        stats["manual_share"] = (recent["routed_to"] == settings.MANUAL_REVIEW).mean()
        stats["psi"] = psi(train_dist, recent["queue"].value_counts(normalize=True).to_dict())
        stats["new_language_share"] = (~known_lang["language"].isin(train_langs)).mean() if len(known_lang) else 0.0
        stats["oov_share"] = oov_share(registry.load(champion.version), recent.dropna(subset=["body"]))
    return stats


def check(ch, force=False):
    from ml_core.storage import log_retrain_check

    stats = collect_stats(ch)
    retrain, reasons = should_retrain(stats, force)
    log.info(f"Переобучение: {retrain}, причины: {reasons}")
    log_retrain_check(ch, stats["champion_version"] or "", retrain, reasons, stats)
    return {"retrain": retrain, "reasons": reasons, "stats": stats}
