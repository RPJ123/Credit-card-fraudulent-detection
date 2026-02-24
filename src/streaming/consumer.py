"""Kafka fraud-detection consumer – scores transactions in real time."""

import json
from typing import Optional

import numpy as np
from confluent_kafka import Consumer, KafkaError, KafkaException

from src.models.predictor import FraudPredictor
from src.streaming.producer import TransactionProducer
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class FraudConsumer:
    """
    Consumes transactions from Kafka, runs fraud prediction,
    and publishes results to a predictions topic.
    """

    def __init__(
        self,
        predictor: Optional[FraudPredictor] = None,
        config: Optional[dict] = None,
    ):
        self.cfg = config or load_config()
        kafka_cfg = self.cfg["streaming"]["kafka"]

        self._consumer = Consumer({
            "bootstrap.servers": kafka_cfg["bootstrap_servers"],
            "group.id": kafka_cfg["consumer_group"],
            "auto.offset.reset": "latest",
        })
        self._consumer.subscribe([kafka_cfg["topic_incoming"]])

        self.predictor = predictor or FraudPredictor(self.cfg).load_model("xgboost")

        self._result_producer = TransactionProducer(self.cfg)
        self._result_topic = kafka_cfg["topic_predictions"]

    def run(self, max_messages: Optional[int] = None) -> None:
        log.info("Fraud consumer started – listening for transactions…")
        count = 0
        try:
            while True:
                msg = self._consumer.poll(timeout=1.0)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    raise KafkaException(msg.error())

                txn = json.loads(msg.value().decode("utf-8"))
                features = np.array(
                    [txn.get(f"V{i}", 0.0) for i in range(1, 29)]
                    + [txn.get("Amount", 0.0), txn.get("Time", 0.0)]
                )
                result = self.predictor.score_transaction(features)
                result["transaction"] = txn

                self._result_producer.send(result)
                count += 1

                if result["alert"]:
                    log.warning(
                        f"ALERT – fraud_prob={result['fraud_probability']:.4f}  "
                        f"risk={result['risk_level']}"
                    )

                if max_messages and count >= max_messages:
                    break
        except KeyboardInterrupt:
            log.info("Consumer interrupted by user")
        finally:
            self._consumer.close()
            self._result_producer.close()
            log.info(f"Consumer stopped after processing {count} messages")
