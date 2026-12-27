"""Asynchronous, non-blocking JSONL inference logger to MinIO/S3.

Design:
- The HTTP request path calls ``InferenceLogger.write(record)`` which only calls
  ``queue.Queue.put_nowait``. It never blocks on network I/O and drops records with
  a Prometheus counter increment if the queue fills up.
- A single background daemon thread drains records in batches (by size or flush
  interval) and uploads JSON Lines objects to:
      ``predictions/date=YYYY-MM-DD/<pod>-<HHMMSSffffff>.jsonl``
- Every record's final outcome (``uploaded``, ``dropped``, ``failed``) is counted in
  ``fraud_api_inference_records_total``.
- On FastAPI shutdown, ``stop()`` drains and flushes any buffered records cleanly.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import threading
import time
from datetime import UTC, datetime
from typing import Any

from fraud_detection.metrics import INFERENCE_RECORDS

log = logging.getLogger("uvicorn.error")


def record_of(
    order: dict[str, Any],
    probability: float,
    is_fraud: bool,
    version: str,
    *,
    order_id: str,
    prediction: int | None = None,
    decision_score: float | None = None,
) -> dict[str, Any]:
    """One log record: request features, order_id, model prediction, timestamp, and model version."""
    features = {k: v for k, v in order.items() if k != "order_id"}
    return {
        "logged_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "order_id": order_id,
        "model_version": version,
        **features,
        "fraud_probability": round(float(probability), 6),
        "decision_score": round(float(decision_score), 6) if decision_score is not None else None,
        "prediction": int(is_fraud) if prediction is None else int(prediction),
        "is_fraud": bool(is_fraud),
    }


class InferenceLogger:
    """Bounded in-memory queue + background batch uploader to S3/MinIO."""

    def __init__(
        self,
        client: Any,
        bucket: str = "inference-logs",
        *,
        pod: str | None = None,
        batch_size: int = 50,
        flush_interval_s: float = 5.0,
        max_queue_size: int = 2000,
    ) -> None:
        self.client = client
        self.bucket = bucket
        self.pod = pod or os.getenv("POD_NAME") or socket.gethostname()
        self.batch_size = max(1, int(batch_size))
        self.flush_interval_s = max(0.1, float(flush_interval_s))
        self.records: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_env(cls) -> InferenceLogger | None:
        """Build an InferenceLogger from environment variables, or None if disabled."""
        endpoint = (os.getenv("INFERENCE_LOG_ENDPOINT") or "").strip()
        enabled_flag = (os.getenv("INFERENCE_LOG_ENABLED") or "").strip().lower()
        if enabled_flag in {"0", "false", "no", "off"} or not endpoint:
            return None

        import boto3
        from botocore.config import Config

        access_key = (
            os.getenv("INFERENCE_LOG_ACCESS_KEY") or os.getenv("AWS_ACCESS_KEY_ID") or ""
        ).strip()
        secret_key = (
            os.getenv("INFERENCE_LOG_SECRET_KEY") or os.getenv("AWS_SECRET_ACCESS_KEY") or ""
        ).strip()
        region = (os.getenv("AWS_DEFAULT_REGION") or "us-east-1").strip()
        bucket = (os.getenv("INFERENCE_LOG_BUCKET") or "inference-logs").strip()

        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                connect_timeout=5,
                read_timeout=10,
                retries={"max_attempts": 2},
                s3={"addressing_style": "path"},
            ),
        )
        return cls(
            client=client,
            bucket=bucket,
            pod=os.getenv("POD_NAME") or socket.gethostname(),
            batch_size=int(os.getenv("INFERENCE_LOG_BATCH_SIZE", "50")),
            flush_interval_s=float(os.getenv("INFERENCE_LOG_FLUSH_SECONDS", "5.0")),
            max_queue_size=int(os.getenv("INFERENCE_LOG_QUEUE_SIZE", "2000")),
        )

    def start(self) -> None:
        """Start the background uploader thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="inference-log-uploader",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal shutdown and flush remaining buffered records before returning."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def write(self, record: dict[str, Any]) -> None:
        """Called on the request path: never blocks, drops the record if the queue is full."""
        try:
            self.records.put_nowait(record)
        except queue.Full:
            INFERENCE_RECORDS.labels("dropped").inc()

    def _upload(self, batch: list[dict[str, Any]]) -> None:
        if not batch:
            return
        now = datetime.now(UTC)
        key = f"predictions/date={now:%Y-%m-%d}/{self.pod}-{now:%H%M%S%f}.jsonl"
        body = "".join(json.dumps(record) + "\n" for record in batch).encode("utf-8")
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=body,
                ContentType="application/x-ndjson",
            )
        except Exception:
            log.exception("could not upload %d inference records to %s", len(batch), key)
            INFERENCE_RECORDS.labels("failed").inc(len(batch))
        else:
            INFERENCE_RECORDS.labels("uploaded").inc(len(batch))

    def _drain_batch(self, batch: list[dict[str, Any]]) -> None:
        while len(batch) < self.batch_size:
            try:
                batch.append(self.records.get_nowait())
            except queue.Empty:
                break

    def _run(self) -> None:
        batch: list[dict[str, Any]] = []
        last_flush = time.monotonic()

        while not self._stop_event.is_set():
            wait_s = max(0.05, self.flush_interval_s - (time.monotonic() - last_flush))
            try:
                item = self.records.get(timeout=min(wait_s, 0.5))
                batch.append(item)
                self._drain_batch(batch)
            except queue.Empty:
                pass

            due = (time.monotonic() - last_flush) >= self.flush_interval_s
            if batch and (len(batch) >= self.batch_size or due):
                self._upload(batch)
                batch = []
                last_flush = time.monotonic()

        # Final graceful drain on shutdown
        while True:
            self._drain_batch(batch)
            if not batch:
                break
            self._upload(batch)
            batch = []
