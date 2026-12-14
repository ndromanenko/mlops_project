import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_manager import LoadedModel, ModelManager


class FakeSource:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.version = None
        self.broken = False

    def champion_version(self):
        return self.version

    def load(self, version):
        if self.broken:
            raise RuntimeError("broken model")
        return LoadedModel(self.pipeline, version, f"run-{version}", list(self.pipeline.classes_), {})


class FakePublisher:
    def __init__(self):
        self.sent = []

    def publish(self, prediction, source, ticket):
        self.sent.append((prediction["ticket_id"], source))

    def close(self):
        pass


TICKET = {"ticket_id": "t1", "subject": "Refund", "body": "I was charged twice, please refund my payment"}


@pytest.fixture
def setup(tiny_pipeline):
    source = FakeSource(tiny_pipeline)
    publisher = FakePublisher()
    app = create_app(ModelManager(source), publisher, enable_kafka=False)
    return app, source, publisher


def test_no_model(setup):
    app, _, _ = setup
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=TICKET).status_code == 503


def test_predict(setup):
    app, source, publisher = setup
    source.version = "1"
    with TestClient(app) as client:
        client.post("/model/reload")
        body = client.post("/predict", json=TICKET).json()
    assert body["ticket_id"] == "t1"
    assert body["model_version"] == "1"
    assert body["top3"][0]["queue"] == body["queue"]
    assert publisher.sent == [("t1", "api")]


def test_batch(setup):
    app, source, _ = setup
    source.version = "1"
    with TestClient(app) as client:
        client.post("/model/reload")
        response = client.post("/predict/batch", json={"tickets": [{"body": "vpn is down"}, {"body": "wrong invoice"}]})
    assert len(response.json()["predictions"]) == 2


def test_empty_body(setup):
    app, _, _ = setup
    with TestClient(app) as client:
        assert client.post("/predict", json={"body": ""}).status_code == 422


def test_hot_swap(setup):
    app, source, _ = setup
    source.version = "1"
    with TestClient(app) as client:
        client.post("/model/reload")
        source.version = "2"
        assert client.post("/model/reload").json() == {"changed": True, "version": "2"}
        assert client.post("/predict", json=TICKET).json()["model_version"] == "2"


def test_broken_model_keeps_old(setup):
    app, source, _ = setup
    source.version = "1"
    with TestClient(app) as client:
        client.post("/model/reload")
        source.version = "2"
        source.broken = True
        assert client.post("/model/reload").json() == {"changed": False, "version": "1"}
        assert client.post("/predict", json=TICKET).status_code == 200
