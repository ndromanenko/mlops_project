from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from ml_core import cycle, evaluate, registry, settings, storage, train
from ml_core.features import CLASSES, texts_from_frame
from ml_core.model import MODEL_TYPES


def metrics(f1):
    values = {"macro_f1": f1, "accuracy": 0.7, "auto_accuracy": 0.9, "coverage": 0.3}
    for cls in CLASSES:
        values[evaluate.class_key(cls)] = 0.6
    return values


@pytest.fixture
def selection(monkeypatch, seed_sample):
    runs = []
    changes = []
    decisions = []
    rows = []
    scores = {"logreg": metrics(0.52), "catboost": metrics(0.6), "knn": metrics(0.55)}
    champion = SimpleNamespace(version="1", run_id="first")
    run = SimpleNamespace(data=SimpleNamespace(tags={"trigger": "bootstrap"}))

    def fit(train_df, val_df, trigger, model_type, cycle_id):
        runs.append((model_type, id(train_df), id(val_df), trigger, cycle_id))
        return {"version": str(len(runs) + 1), "run_id": model_type, "train_rows": len(train_df),
                "candidate_metrics": scores[model_type]}

    def baseline(pipeline, val_df):
        assert pipeline == "model-1"
        assert val_df is seed_sample
        return metrics(0.5)

    def split(labeled, fresh_since):
        assert labeled is seed_sample
        return seed_sample.iloc[:100], seed_sample

    monkeypatch.setattr(cycle, "check_retrain", lambda force: {"retrain": True})
    monkeypatch.setattr(storage, "get_client", lambda: "ch")
    monkeypatch.setattr(storage, "fetch_labeled_tickets", lambda ch, limit: seed_sample)
    monkeypatch.setattr(train, "split_retrain_data", split)
    monkeypatch.setattr(train, "train_candidate", fit)
    monkeypatch.setattr(registry, "champion", lambda: champion)
    monkeypatch.setattr(registry.client, "get_run", lambda run_id: run)
    monkeypatch.setattr(registry, "load", lambda version: f"model-{version}")
    monkeypatch.setattr(evaluate, "score_model", baseline)
    monkeypatch.setattr(registry, "set_champion", changes.append)
    monkeypatch.setattr(registry, "log_decision", lambda version, cycle_id, c: decisions.append(c))
    monkeypatch.setattr(storage, "log_registry_decision", lambda ch, result: rows.append(result))
    monkeypatch.setattr(cycle, "notify_service", lambda: changes.append("reload"))
    return SimpleNamespace(runs=runs, changes=changes, decisions=decisions, rows=rows, scores=scores)


def test_one_snapshot_one_winner_one_reload(selection):
    result = cycle.run_cycle(model_type="auto")
    assert result["model"] == "catboost"
    assert result["version"] == "3"
    assert selection.changes == ["3", "reload"]
    assert [r[0] for r in selection.runs] == list(MODEL_TYPES)
    assert len({r[1:] for r in selection.runs}) == 1
    assert len(selection.rows) == 3
    assert selection.rows == selection.decisions
    assert all(r["champion_version"] == "1" for r in selection.rows)
    assert [r["decision"] for r in selection.rows] == ["rejected", "published", "rejected"]


@pytest.mark.parametrize("model_type", ["auto", "logreg", "catboost", "knn"])
def test_force_keeps_quality_checks(selection, model_type):
    for score in selection.scores.values():
        score["auto_accuracy"] = 0.7
    result = cycle.run_cycle(force=True, model_type=model_type)
    assert result["result"] == "rejected"
    assert not selection.changes
    expected = list(MODEL_TYPES) if model_type == "auto" else [model_type]
    assert [r[0] for r in selection.runs] == expected
    assert all(r["decision"] == "rejected" for r in selection.rows)


def test_no_training_without_trigger(selection, monkeypatch):
    monkeypatch.setattr(cycle, "check_retrain", lambda force: {"retrain": False})
    assert cycle.run_cycle()["result"] == "skipped"
    assert not selection.runs and not selection.changes


def test_champion_changed_during_training(selection, monkeypatch):
    monkeypatch.setattr(registry, "champion_version", lambda: "9")
    assert cycle.run_cycle(model_type="auto")["result"] == "rejected"
    assert not selection.changes
    assert all("изменился" in r["reason"] for r in selection.rows)


def test_failed_training_does_not_publish_partial_results(selection):
    del selection.scores["knn"]
    with pytest.raises(KeyError, match="knn"):
        cycle.run_cycle(model_type="auto")
    assert not selection.changes


def test_split_keeps_repeated_text_out_of_training(seed_sample, tmp_path, monkeypatch):
    seed, stream = train.split_training_frame(seed_sample)
    monkeypatch.setattr(settings, "SEED_PATH", tmp_path / "seed.parquet")
    monkeypatch.setattr(settings, "MIN_WINDOW", 5)
    seed.to_parquet(settings.SEED_PATH, index=False)
    first, val = train.split_retrain_data(stream)
    repeated = stream.copy()
    repeated["ticket_id"] += "-1"
    repeated["body"] = repeated["body"].str.upper() + " 123"
    next_train, next_val = train.split_retrain_data(pd.concat([repeated, stream, seed]))
    assert len(next_val) >= 5
    assert set(texts_from_frame(first)) == set(texts_from_frame(next_train))
    assert set(texts_from_frame(val)) == set(texts_from_frame(next_val))
    assert not set(texts_from_frame(next_train)) & set(texts_from_frame(next_val))
    assert len(next_train) == len(set(texts_from_frame(next_train)))


def test_legacy_champion_only_uses_fresh_text(seed_sample, tmp_path, monkeypatch):
    seed, stream = train.split_training_frame(seed_sample)
    monkeypatch.setattr(settings, "SEED_PATH", tmp_path / "seed.parquet")
    seed.to_parquet(settings.SEED_PATH, index=False)
    cutoff = datetime(2026, 1, 2, tzinfo=timezone.utc)
    old = stream.assign(created_at="2026-01-01")
    new = stream.assign(ticket_id=stream.ticket_id + "-1", created_at="2026-01-03")
    _, val = train.split_retrain_data(pd.concat([new, old]), cutoff)
    assert val.empty
    _, val = train.split_retrain_data(new, cutoff)
    assert not val.empty


def test_last_training_time_is_snapshot_not_registration(monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    versions = [
        SimpleNamespace(tags={"decision": "published"}, creation_timestamp=1000),
        SimpleNamespace(tags={"decision": "rejected", "cycle_id": start.isoformat()}),
        SimpleNamespace(tags={}, creation_timestamp=2000000000000),
    ]
    monkeypatch.setattr(registry.client, "search_model_versions", lambda query: versions)
    assert registry.last_training_time() == start
