"""Zero-dependency HTTP load test script for the fraud-api service.

Supports either a fixed request count (--requests) or timed run (--duration),
with an optional JSON payload file (--body). Useful for triggering HPA scale-up
and verifying zero-downtime rolling updates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_TRANSACTION: dict[str, float] = {
    "Time": 1000.0,
    "V1": -1.3598,
    "V2": -0.0728,
    "V3": 2.5363,
    "V4": 1.3782,
    "V5": -0.3383,
    "V6": 0.4624,
    "V7": 0.2396,
    "V8": 0.0987,
    "V9": 0.3638,
    "V10": 0.0908,
    "V11": -0.5516,
    "V12": -0.6178,
    "V13": -0.9914,
    "V14": -0.3112,
    "V15": 1.4682,
    "V16": -0.4704,
    "V17": 0.2080,
    "V18": 0.0258,
    "V19": 0.4040,
    "V20": 0.2514,
    "V21": -0.0183,
    "V22": 0.2778,
    "V23": -0.1105,
    "V24": 0.0669,
    "V25": 0.1285,
    "V26": -0.1891,
    "V27": 0.1336,
    "V28": -0.0211,
    "Amount": 149.62,
}


def load_payload(url: str, body_path: Path | None, batch_size: int) -> bytes:
    """Load JSON body from --body file or build a default valid payload."""
    if body_path is not None:
        return body_path.read_bytes()
    if url.rstrip("/").endswith("/predict/batch"):
        body: dict[str, object] = {"transactions": [SAMPLE_TRANSACTION] * batch_size}
    else:
        body = SAMPLE_TRANSACTION
    return json.dumps(body).encode("utf-8")


def send_once(url: str, payload: bytes, timeout: float) -> tuple[bool, float]:
    """Send a single POST request and return (ok, latency_ms)."""
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
        ok = True
    except (urllib.error.URLError, ConnectionError):
        # HTTP error, refused connection, or dropped connection
        ok = False
    latency_ms = (time.perf_counter() - started) * 1000.0
    return ok, latency_ms


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_load_test(
    url: str,
    payload: bytes,
    total_requests: int | None,
    duration: float | None,
    concurrency: int,
    timeout: float,
    report_interval: float,
) -> int:
    started_at = time.monotonic()
    deadline = started_at + duration if duration is not None else None
    counter = itertools.count(1)
    done_event = threading.Event()

    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}
    latencies: list[float] = []

    def next_allowed() -> bool:
        if deadline is not None and time.monotonic() >= deadline:
            return False
        return not (total_requests is not None and next(counter) > total_requests)

    def worker() -> None:
        while next_allowed():
            ok, latency_ms = send_once(url, payload, timeout)
            with lock:
                if ok:
                    stats["ok"] += 1
                else:
                    stats["fail"] += 1
                latencies.append(latency_ms)

    mode = (
        f"requests={total_requests}" if total_requests is not None else f"duration={duration:.0f}s"
    )
    print(
        f"Starting load test -> url={url} {mode} concurrency={concurrency}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]

        def _monitor() -> None:
            next_report = started_at + report_interval
            while not done_event.wait(0.25):
                now = time.monotonic()
                if report_interval > 0 and now >= next_report:
                    with lock:
                        ok_count = stats["ok"]
                        fail_count = stats["fail"]
                        recent = list(latencies[-200:])
                    elapsed = max(now - started_at, 1e-6)
                    rps = (ok_count + fail_count) / elapsed
                    p95 = percentile(recent, 95)
                    print(
                        f"[{elapsed:5.1f}s] ok={ok_count} fail={fail_count} "
                        f"rps={rps:6.1f} p95={p95:6.1f}ms",
                        flush=True,
                    )
                    next_report = now + report_interval

        monitor_thread = threading.Thread(target=_monitor, daemon=True)
        monitor_thread.start()

        for fut in futures:
            fut.result()
        done_event.set()
        monitor_thread.join(timeout=1.0)

    total_elapsed = max(time.monotonic() - started_at, 1e-6)
    total = stats["ok"] + stats["fail"]
    rps = total / total_elapsed
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)

    print(
        f"Done in {total_elapsed:.1f}s | total={total} ok={stats['ok']} fail={stats['fail']} "
        f"| rps={rps:.1f} | p50={p50:.1f}ms p95={p95:.1f}ms p99={p99:.1f}ms",
        flush=True,
    )
    return 0 if stats["fail"] == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load test script for fraud-api")
    parser.add_argument(
        "url",
        nargs="?",
        default="http://127.0.0.1:8000/predict",
        help="Target endpoint URL (default: http://127.0.0.1:8000/predict).",
    )
    parser.add_argument(
        "--body",
        type=Path,
        default=None,
        help="Path to JSON request payload file (e.g. examples/request.json).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=None,
        help="Total number of requests to send (e.g. 4500).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Total test duration in seconds (used when --requests is not set; default: 60).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Number of concurrent worker threads (default: 16).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Transactions per request when targeting /predict/batch without --body.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-request timeout in seconds (default: 10).",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=5.0,
        help="Progress log interval in seconds (default: 5).",
    )
    args = parser.parse_args()
    if args.requests is None and args.duration is None:
        args.duration = 60.0
    return args


def main() -> int:
    args = parse_args()
    payload = load_payload(args.url, args.body, args.batch_size)
    return run_load_test(
        url=args.url,
        payload=payload,
        total_requests=args.requests,
        duration=args.duration,
        concurrency=args.concurrency,
        timeout=args.timeout,
        report_interval=args.report_interval,
    )


if __name__ == "__main__":
    sys.exit(main())
