import pytest

from ml_core import settings
from ml_core.evaluate import class_key, decide
from ml_core.features import CLASSES
from ml_core.retrain_policy import psi, should_retrain


def make_stats(**overrides):
    stats = {
        "champion_version": "3",
        "new_labels": settings.MIN_NEW_LABELS + 1,
        "window_size": 1000,
        "labeled_window_size": 800,
        "online_accuracy": 0.65,
        "baseline_accuracy": 0.65,
        "manual_share": 0.70,
        "baseline_manual_share": 0.70,
        "psi": 0.01,
        "oov_share": 0.05,
        "new_language_share": 0.0,
        "model_age_hours": 1.0,
    }
    stats.update(overrides)
    return stats


def test_no_triggers():
    assert should_retrain(make_stats()) == (False, [])


@pytest.mark.parametrize("override, code", [
    ({"online_accuracy": 0.55}, "B1"),
    ({"manual_share": 0.85}, "B2"),
    ({"psi": 0.5}, "B3"),
    ({"oov_share": 0.6}, "B4"),
    ({"new_language_share": 0.5}, "B4"),
    ({"model_age_hours": settings.MAX_MODEL_AGE_HOURS + 1}, "B5"),
])
def test_trigger(override, code):
    retrain, reasons = should_retrain(make_stats(**override))
    assert retrain
    assert reasons[0].startswith(code)


def test_not_enough_labels():
    retrain, reasons = should_retrain(make_stats(new_labels=0, psi=0.5))
    assert not retrain
    assert reasons[0].startswith("A")


def test_force():
    retrain, reasons = should_retrain(make_stats(new_labels=0), force=True)
    assert retrain
    assert reasons[0].startswith("B6")


def test_small_window():
    assert not should_retrain(make_stats(window_size=10, labeled_window_size=10, online_accuracy=0.0, psi=5.0))[0]


def test_no_champion():
    assert should_retrain(make_stats(champion_version=None))[0]


def test_psi():
    uniform = {c: 1 / len(CLASSES) for c in CLASSES}
    assert psi(uniform, uniform) == pytest.approx(0)
    assert psi(uniform, {CLASSES[0]: 0.9, CLASSES[1]: 0.1}) > settings.PSI_MAX


def make_metrics(macro_f1=0.5, auto_accuracy=0.9):
    metrics = {"macro_f1": macro_f1, "auto_accuracy": auto_accuracy}
    metrics.update({class_key(c): 0.5 for c in CLASSES})
    return metrics


def test_first_model_published():
    assert decide(make_metrics(), None)[0] == "published"


def test_small_drop_published():
    assert decide(make_metrics(macro_f1=0.498), make_metrics())[0] == "published"


def test_worse_rejected():
    assert decide(make_metrics(macro_f1=0.45), make_metrics())[0] == "rejected"


def test_department_drop_rejected():
    candidate = make_metrics(macro_f1=0.6)
    candidate["f1_hr"] = 0.3
    decision, reason = decide(candidate, make_metrics())
    assert decision == "rejected"
    assert "HR" in reason


def test_low_auto_accuracy_rejected():
    assert decide(make_metrics(macro_f1=0.6, auto_accuracy=0.7), make_metrics())[0] == "rejected"
