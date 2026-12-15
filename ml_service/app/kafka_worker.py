import json
import threading

from kafka import KafkaConsumer, KafkaProducer

from app import metrics
from ml_core import settings
from ml_core.logger_config import get_logger

log = get_logger("kafka_worker")


class PredictionPublisher:
    def __init__(self):
        self.producer = KafkaProducer(
            bootstrap_servers=settings.KAFKA_BROKERS,
            acks="all",
            value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
        )

    def publish(self, prediction, source, ticket):
        self.producer.send(settings.PREDICTIONS_TOPIC, {
            "ticket_id": prediction["ticket_id"],
            "subject": ticket.get("subject"),
            "body": ticket.get("body"),
            "language": ticket.get("language") or "",
            "queue": prediction["queue"],
            "confidence": prediction["confidence"],
            "routed_to": prediction["routed_to"],
            "top3": prediction["top3"],
            "model_version": prediction["model_version"],
            "source": source,
            "latency_ms": prediction["latency_ms"],
            "created_at": prediction["created_at"].strftime("%Y-%m-%d %H:%M:%S.%f"),
        })

    def publish_feedback(self, ticket_id, true_queue, labeled_at):
        self.producer.send(settings.FEEDBACK_TOPIC, {
            "ticket_id": ticket_id,
            "true_queue": true_queue,
            "labeled_at": labeled_at.strftime("%Y-%m-%d %H:%M:%S.%f"),
        }).get(timeout=10)

    def close(self):
        self.producer.flush()
        self.producer.close()


class TicketConsumer:
    def __init__(self, manager, publisher):
        self.manager = manager
        self.publisher = publisher

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        self.manager.wait_until_ready()
        consumer = KafkaConsumer(
            settings.TICKETS_TOPIC,
            bootstrap_servers=settings.KAFKA_BROKERS,
            group_id="ml-service",
            auto_offset_reset="earliest",
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        )
        log.info(f"Слушаю {settings.TICKETS_TOPIC}")
        while True:
            batch = consumer.poll(timeout_ms=1000, max_records=100)
            tickets = [record.value for records in batch.values() for record in records]
            if not tickets:
                continue
            try:
                predictions = self.manager.predict(tickets, "kafka")
            except Exception:
                metrics.ERRORS.labels(source="kafka").inc(len(tickets))
                log.exception("Ошибка обработки пачки тикетов")
                continue
            for ticket, prediction in zip(tickets, predictions):
                self.publisher.publish(prediction, "kafka", ticket)
