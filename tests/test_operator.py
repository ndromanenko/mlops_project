from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import create_app


class Manager:
    ready = True
    model = SimpleNamespace(classes=["billing", "technical"])

    def start_watcher(self, interval):
        pass

    def stop(self):
        pass


class Publisher:
    def __init__(self, fail=False):
        self.fail = fail
        self.sent = []

    def publish_feedback(self, ticket_id, true_queue, labeled_at):
        if self.fail:
            raise RuntimeError("broker failure")
        self.sent.append((ticket_id, true_queue, labeled_at))

    def close(self):
        pass


def test_feedback_acknowledgement_and_failures():
    publisher = Publisher()
    with TestClient(create_app(Manager(), publisher, enable_kafka=False)) as client:
        assert client.post('/feedback', json={'ticket_id': '1', 'true_queue': 'unknown'}).status_code == 422
        assert not publisher.sent
        response = client.post('/feedback', json={'ticket_id': '1', 'true_queue': 'billing'})
        assert response.json() == {'status': 'acknowledged'}
        assert publisher.sent[0][:2] == ('1', 'billing')
        publisher.fail = True
        assert client.post('/feedback', json={'ticket_id': '1', 'true_queue': 'billing'}).status_code == 503
    with TestClient(create_app(Manager(), enable_kafka=False)) as client:
        assert client.post('/feedback', json={'ticket_id': '1', 'true_queue': 'billing'}).status_code == 503


def test_history_is_bounded_and_unavailable_is_reported(monkeypatch):
    import ml_core.storage

    class Client:
        def query(self, query, parameters):
            assert parameters == {'limit': 1}
            assert 'subject' not in query and 'body' not in query
            return SimpleNamespace(
                column_names=['ticket_id', 'queue', 'confidence', 'routed_to', 'model_version', 'created_at', 'true_queue'],
                result_rows=[('1', 'billing', 0.9, 'billing', '2', '2026-01-01T00:00:00Z', 'technical')],
            )

        def close(self):
            pass

    monkeypatch.setattr(ml_core.storage, 'get_client', Client)
    with TestClient(create_app(Manager(), enable_kafka=False)) as client:
        assert client.get('/').status_code == 200
        assert client.get('/history?limit=101').status_code == 422
        assert client.get('/history?limit=1').json()[0]['true_queue'] == 'technical'
        def fail():
            raise RuntimeError('database unavailable')
        monkeypatch.setattr(ml_core.storage, 'get_client', fail)
        assert client.get('/history').status_code == 503
