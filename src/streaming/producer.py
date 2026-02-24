"""Kafka transaction producer – publishes incoming transactions to a topic."""

import json
import time
from typing import Optional

from confluent_kafka import Producer

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class TransactionProducer:
    """Publishes transaction events to Kafka."""

    def __init__(self, config: Optional[dict] = None):
        cfg = config or load_config()
        kafka_cfg = cfg["streaming"]["kafka"]
        self.topic = kafka_cfg["topic_incoming"]
        self._producer = Producer(
            {"bootstrap.servers": kafka_cfg["bootstrap_servers"]}
        )

    def _delivery_report(self, err, msg):
        if err:
            log.error(f"Delivery failed: {err}")
        else:
            log.debug(f"Delivered to {msg.topic()} [{msg.partition()}] @ {msg.offset()}")

    def send(self, transaction: dict) -> None:
        payload = json.dumps(transaction).encode("utf-8")
        self._producer.produce(
            self.topic, value=payload, callback=self._delivery_report
        )
        self._producer.poll(0)

    def send_batch(self, transactions: list) -> None:
        for txn in transactions:
            self.send(txn)
        self._producer.flush()
        log.info(f"Flushed batch of {len(transactions)} transactions")

    def close(self) -> None:
        self._producer.flush()
        log.info("Producer closed")
