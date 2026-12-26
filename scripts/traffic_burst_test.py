"""Phased traffic & burst generator for testing the Fraud API Grafana dashboard.

Replays real transaction rows from a CSV dataset (e.g. data/raw/fraud_test.csv) with:
  1. Baseline traffic at --base-rps (default: 8 req/s) for --base-before seconds
  2. Burst wave at --burst-rps (default: 40 req/s) for --burst-duration seconds (default: 120 s)
  3. Cooldown back to --base-rps for --base-after seconds
Plus periodic invalid requests (422 malformed /predict payloads and 404 random paths)
to exercise error-rate panels and verify low-cardinality /metrics labels.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FEATURE_COLS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def load_csv_payloads(csv_path: Path, start_row: int, max_rows: int | None) -> list[bytes]:
    """Load real transaction rows from CSV and pre-encode them as JSON bytes."""
    payloads: list[bytes] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for idx, row in enumerate(reader):
            if idx < start_row:
                continue
            if max_rows is not None and len(payloads) >= max_rows:
                break
            body = {col: float(row[col]) for col in FEATURE_COLS}
            payloads.append(json.dumps(body).encode("utf-8"))
    if not payloads:
        raise ValueError(f"No rows loaded from {csv_path} (start_row={start_row})")
    return payloads


def send_request(
    url: str,
    method: str,
    payload: bytes | None,
    timeout: float,
) -> tuple[int, float]:
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            code = resp.status
    except urllib.error.HTTPError as exc:
        exc.read()
        code = exc.code
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        code = 0
    return code, (time.perf_counter() - started) * 1000.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_phase(
    name: str,
    base_url: str,
    payload_cycle: itertools.cycle[bytes],
    rps: float,
    duration: float,
    invalid_every: int,
    timeout: float,
    pool: ThreadPoolExecutor,
    seq_counter: itertools.count[int],
) -> None:
    if duration <= 0 or rps <= 0:
        return

    print(
        f"\n=== Phase: {name} | target={rps:.1f} req/s | duration={duration:.0f}s ===", flush=True
    )
    lock = threading.Lock()
    statuses: Counter[int] = Counter()
    latencies: list[float] = []
    invalid_payload = json.dumps({"Amount": -999.0}).encode("utf-8")

    started = time.monotonic()
    deadline = started + duration
    next_tick = started
    next_report = started + 10.0
    interval = 1.0 / rps

    def _fire(req_num: int) -> None:
        if invalid_every > 0 and req_num % invalid_every == 0:
            if (req_num // invalid_every) % 2 == 1:
                # 422 validation error on /predict
                code, ms = send_request(f"{base_url}/predict", "POST", invalid_payload, timeout)
            else:
                # 404 random path -> verifies endpoint="unmatched" low cardinality
                code, ms = send_request(f"{base_url}/random-probe-{req_num}", "GET", None, timeout)
        else:
            code, ms = send_request(f"{base_url}/predict", "POST", next(payload_cycle), timeout)
        with lock:
            statuses[code] += 1
            latencies.append(ms)

    futures = []
    while True:
        now = time.monotonic()
        if now >= deadline:
            break
        if now < next_tick:
            time.sleep(min(next_tick - now, 0.05))
            continue

        req_num = next(seq_counter)
        futures.append(pool.submit(_fire, req_num))
        next_tick += interval

        if now >= next_report:
            with lock:
                snap = dict(sorted(statuses.items()))
                total = sum(statuses.values())
                p95 = percentile(latencies[-300:], 95)
            elapsed = max(now - started, 1e-6)
            print(
                f"  [{elapsed:5.1f}s] sent={total} actual_rps={total / elapsed:5.1f} "
                f"p95={p95:5.1f}ms statuses={snap}",
                flush=True,
            )
            next_report = now + 10.0

    for fut in futures:
        fut.result()

    elapsed = max(time.monotonic() - started, 1e-6)
    total = sum(statuses.values())
    print(
        f"  [DONE {elapsed:5.1f}s] total={total} actual_rps={total / elapsed:5.1f} "
        f"p50={percentile(latencies, 50):.1f}ms p95={percentile(latencies, 95):.1f}ms "
        f"statuses={dict(sorted(statuses.items()))}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Baseline + 2-minute burst traffic test for Fraud API Grafana dashboard."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of fraud-api (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/fraud_test.csv"),
        help="CSV dataset of transactions to replay (default: data/raw/fraud_test.csv).",
    )
    parser.add_argument("--start-row", type=int, default=0, help="Starting row index in CSV.")
    parser.add_argument("--max-rows", type=int, default=None, help="Max rows to load from CSV.")
    parser.add_argument("--base-rps", type=float, default=8.0, help="Baseline RPS (default: 8).")
    parser.add_argument("--burst-rps", type=float, default=40.0, help="Burst RPS (default: 40).")
    parser.add_argument(
        "--base-before",
        type=float,
        default=60.0,
        help="Baseline phase duration before burst in seconds (default: 60).",
    )
    parser.add_argument(
        "--burst-duration",
        type=float,
        default=120.0,
        help="Burst wave duration in seconds (default: 120 = 2 minutes).",
    )
    parser.add_argument(
        "--base-after",
        type=float,
        default=60.0,
        help="Baseline cooldown duration after burst in seconds (default: 60).",
    )
    parser.add_argument(
        "--invalid-every",
        type=int,
        default=50,
        help="Inject one invalid request (alternating 422 / 404) every N requests (0 disables).",
    )
    parser.add_argument("--workers", type=int, default=64, help="Max worker threads (default: 64).")
    parser.add_argument("--timeout", type=float, default=10.0, help="Request timeout in seconds.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    payloads = load_csv_payloads(args.csv, args.start_row, args.max_rows)
    print(
        f"Loaded {len(payloads)} real transactions from {args.csv} -> target={base_url}",
        flush=True,
    )

    payload_cycle = itertools.cycle(payloads)
    seq_counter = itertools.count(1)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        run_phase(
            "baseline-before",
            base_url,
            payload_cycle,
            args.base_rps,
            args.base_before,
            args.invalid_every,
            args.timeout,
            pool,
            seq_counter,
        )
        run_phase(
            "burst-wave",
            base_url,
            payload_cycle,
            args.burst_rps,
            args.burst_duration,
            args.invalid_every,
            args.timeout,
            pool,
            seq_counter,
        )
        run_phase(
            "baseline-after",
            base_url,
            payload_cycle,
            args.base_rps,
            args.base_after,
            args.invalid_every,
            args.timeout,
            pool,
            seq_counter,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
