import json
import os
import random
import time
from datetime import datetime, timezone

import pandas as pd
from kafka import KafkaProducer
from loguru import logger

BROKERS = os.getenv("KAFKA_BROKERS", "kafka:9092")
STREAM_PATH = os.getenv("STREAM_PATH", "/data/stream.parquet")
SEND_INTERVAL = float(os.getenv("SEND_INTERVAL_SECONDS", 0.1))
FEEDBACK_DELAY = float(os.getenv("FEEDBACK_DELAY_SECONDS", 15))
FEEDBACK_RATE = float(os.getenv("FEEDBACK_RATE", 0.8))


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


producer = KafkaProducer(
    bootstrap_servers=BROKERS,
    value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
)
stream = pd.read_parquet(STREAM_PATH)
stream = stream.astype(object).where(stream.notna(), None)
pending = []
round_num = 0

while True:
    logger.info(f"Круг {round_num}: {len(stream)} тикетов")
    for i, row in enumerate(stream.itertuples()):
        if i % 1000 == 0:
            logger.info(f"Отправлено {i}, фаза {row.phase}")
        ticket_id = f"{row.ticket_id}-{round_num}"
        producer.send("tickets", {
            "ticket_id": ticket_id,
            "subject": row.subject,
            "body": row.body,
            "language": row.language,
            "created_at": now(),
        })
        if random.random() < FEEDBACK_RATE:
            pending.append((time.time() + FEEDBACK_DELAY, ticket_id, row.queue))
        while pending and pending[0][0] <= time.time():
            _, fid, queue = pending.pop(0)
            producer.send("feedback", {"ticket_id": fid, "true_queue": queue, "labeled_at": now()})
        time.sleep(SEND_INTERVAL)
    round_num += 1
