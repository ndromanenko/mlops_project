import cloudpickle
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression

from app.main import create_app
from app.model_manager import LoadedModel, ModelManager
from ml_core import registry, settings
from ml_core.evaluate import confusion_frame, score_model, select_best
from ml_core.features import CLASSES
from ml_core.model import MODEL_TYPES, build_pipeline
from ml_core.retrain_policy import oov_share
from ml_core.train import split_training_frame
from scripts import compare_models


class FakeSource:
    def __init__(self, models):
        self.models = models
        self.version = "1"
        self.broken = False

    def champion_version(self):
        if self.broken:
            raise RuntimeError("offline")
        return self.version

    def load(self, version):
        return self.models[version]


@pytest.fixture(scope="module", params=["catboost", "knn"])
def candidate(request, seed_sample):
    train_df, val_df = split_training_frame(seed_sample)
    model_type = request.param
    pipeline = build_pipeline(model_type)
    if model_type == "catboost":
        pipeline.set_params(clf__iterations=5, clf__thread_count=1)
    pipeline.fit(train_df[["subject", "body"]], train_df["queue"])
    return model_type, pipeline, val_df


def test_default_and_invalid_classifier():
    assert isinstance(build_pipeline().named_steps["clf"], LogisticRegression)
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("typo")


def test_sparse_pipeline_and_round_trip(candidate):
    _, pipeline, val_df = candidate
    inputs = val_df[["subject", "body"]]
    assert issparse(pipeline[:-1].transform(inputs))
    restored = cloudpickle.loads(cloudpickle.dumps(pipeline))
    assert list(restored.classes_) == CLASSES
    proba = restored.predict_proba(inputs)
    assert proba.shape == (len(val_df), len(CLASSES))
    np.testing.assert_allclose(proba, pipeline.predict_proba(inputs))
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert confusion_frame(restored, val_df).to_numpy().sum() == len(val_df)
    assert 0 <= score_model(restored, val_df)["macro_f1"] <= 1
    assert 0 <= oov_share(restored, val_df) <= 1


def test_api_switches_between_classifiers(candidate, tiny_pipeline):
    model_type, pipeline, _ = candidate
    source = FakeSource({
        "1": LoadedModel(tiny_pipeline, "1", "first", CLASSES, {}, algorithm="tfidf_logreg"),
        "2": LoadedModel(pipeline, "2", "second", CLASSES, {}, algorithm=f"tfidf_{model_type}"),
    })
    app = create_app(ModelManager(source), enable_kafka=False)
    with TestClient(app) as client:
        client.post("/model/reload")
        assert client.get("/model").json()["algorithm"] == "tfidf_logreg"
        source.version = "2"
        assert client.post("/model/reload").json()["version"] == "2"
        assert client.get("/model").json()["algorithm"] == f"tfidf_{model_type}"

        ticket = {"body": "Please refund my payment."}
        body = client.post("/predict", json=ticket).json()
        batch = client.post("/predict/batch", json={"tickets": [ticket, {"body": "Hilfe"}]})
        assert body["model_version"] == "2"
        assert len(body["top3"]) == 3
        assert body["queue"] == body["top3"][0]["queue"]
        assert batch.json()["predictions"][0]["queue"] == body["queue"]

        source.broken = True
        assert client.post("/model/reload").json() == {"changed": False, "version": "2"}


def test_knn_unknown_words_go_to_manual_review(seed_sample):
    pipeline = build_pipeline("knn")
    pipeline.fit(seed_sample[["subject", "body"]], seed_sample["queue"])
    model = LoadedModel(pipeline, "1", "first", CLASSES, {}, algorithm="tfidf_knn")
    app = create_app(ModelManager(FakeSource({"1": model})), enable_kafka=False)
    with TestClient(app) as client:
        client.post("/model/reload")
        tickets = [{"body": "Please refund my payment."}, {"body": "123456"}]
        batch = client.post("/predict/batch", json={"tickets": tickets}).json()["predictions"]
        single = client.post("/predict", json=tickets[0]).json()
    assert batch[0]["top3"] == single["top3"]
    assert batch[1]["routed_to"] == settings.MANUAL_REVIEW
    assert batch[1]["confidence"] == pytest.approx(1 / len(CLASSES))
    assert batch[1]["queue"] == batch[1]["top3"][0]["queue"] == CLASSES[0]


def test_comparison_checks_both_candidates(seed_sample, monkeypatch, tmp_path):
    seed, test = split_training_frame(seed_sample)
    seed.to_parquet(tmp_path / "seed.parquet", index=False)
    test.to_parquet(tmp_path / "test.parquet", index=False)
    monkeypatch.setattr(settings, "SEED_PATH", tmp_path / "seed.parquet")
    monkeypatch.setattr(settings, "TEST_PATH", tmp_path / "test.parquet")
    result = compare_models.compare_models()
    models = result["models"]
    assert set(models) == set(MODEL_TYPES)
    assert result["train_rows"] + result["validation_rows"] == len(seed)
    assert result["test_rows"] == len(test)
    scores = {name: models[name]["validation"] for name in ("catboost", "knn")}
    winner, decisions = select_best(scores, models["logreg"]["validation"])
    assert result["simulated_winner"] == (winner or "logreg")
    assert result["simulated_promotions"] == decisions
    assert all(m["features"] == models["logreg"]["features"] for m in models.values())
    assert result["simulated_promotion"] == result["simulated_promotions"]["catboost"]


def test_registry_failure_is_not_first_model(monkeypatch):
    class Client:
        broken = True

        def get_model_version_by_alias(self, name, alias):
            if self.broken:
                raise MlflowException("unavailable")
            message = f"Registered model alias {alias} not found."
            raise MlflowException.invalid_parameter_value(message)

    client = Client()
    monkeypatch.setattr(registry, "client", client)
    with pytest.raises(MlflowException, match="unavailable"):
        registry.champion()
    client.broken = False
    assert registry.champion() is None
