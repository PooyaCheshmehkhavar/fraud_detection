"""Tamper-resistant metric comparison and CI quality gate for fraud_detection.

Security / governance invariant:
    Thresholds such as MAX_F1_DROP, MIN_F1_FRAUD, and MIN_RECALL_FRAUD live
    exclusively in this module (governed by CI / CODEOWNERS) and are NEVER
    read from configs/train.yaml. If a PR injects max_f1_drop into train.yaml,
    this script explicitly fails the gate.

Usage:
    poetry run python -m fraud_detection.compare_metrics \
        --baseline /tmp/baseline_metrics.json \
        --candidate fraud_detection/reports/metrics.json \
        --config fraud_detection/configs/train.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Policy thresholds governed by CI (NOT configurable via configs/train.yaml)
MAX_F1_DROP: float = 0.01
MIN_F1_FRAUD: float = 0.70
MIN_RECALL_FRAUD: float = 0.70
PRIMARY_METRIC: str = "f1_fraud"

FORBIDDEN_TRAIN_YAML_KEYS: frozenset[str] = frozenset(
    {"max_f1_drop", "min_f1_fraud", "min_recall_fraud"}
)


@dataclass(frozen=True)
class GateEvaluation:
    passed: bool
    primary_metric: str
    baseline_value: float
    candidate_value: float
    drop: float
    max_f1_drop: float
    candidate_recall: float
    min_f1_fraud: float
    min_recall_fraud: float
    failures: tuple[str, ...]


def _load_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    metrics_obj = raw.get("metrics", raw) if isinstance(raw, dict) else {}
    if not isinstance(metrics_obj, dict) or not metrics_obj:
        raise ValueError(f"Invalid or empty metrics payload in {path}")
    return {str(k): float(v) for k, v in metrics_obj.items() if isinstance(v, (int, float))}


def _find_forbidden_keys(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            full_path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in FORBIDDEN_TRAIN_YAML_KEYS:
                found.append(full_path)
            found.extend(_find_forbidden_keys(value, prefix=full_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_forbidden_keys(item, prefix=f"{prefix}[{idx}]"))
    return found


def assert_train_config_untampered(config_path: Path) -> None:
    """Reject configs/train.yaml if it attempts to define quality-gate thresholds."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    forbidden = _find_forbidden_keys(cfg)
    if forbidden:
        joined = ", ".join(forbidden)
        raise ValueError(
            f"Policy violation in {config_path}: forbidden quality-gate key(s) found ({joined}). "
            "Thresholds like max_f1_drop must only be managed in compare_metrics.py / CI."
        )


def evaluate_quality_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    primary_metric: str = PRIMARY_METRIC,
    max_f1_drop: float = MAX_F1_DROP,
    min_f1_fraud: float = MIN_F1_FRAUD,
    min_recall_fraud: float = MIN_RECALL_FRAUD,
) -> GateEvaluation:
    """Compare candidate metrics against baseline metrics and fixed policy floors."""
    if primary_metric not in baseline:
        raise KeyError(f"Primary metric {primary_metric!r} missing from baseline metrics.")
    if primary_metric not in candidate:
        raise KeyError(f"Primary metric {primary_metric!r} missing from candidate metrics.")
    if "recall_fraud" not in candidate:
        raise KeyError("Metric 'recall_fraud' missing from candidate metrics.")

    base_val = round(float(baseline[primary_metric]), 6)
    cand_val = round(float(candidate[primary_metric]), 6)
    cand_recall = round(float(candidate["recall_fraud"]), 6)
    drop = round(base_val - cand_val, 6)

    failures: list[str] = []
    if cand_val < min_f1_fraud:
        failures.append(f"candidate {primary_metric}={cand_val:.6f} < min_f1_fraud={min_f1_fraud}")
    if cand_recall < min_recall_fraud:
        failures.append(
            f"candidate recall_fraud={cand_recall:.6f} < min_recall_fraud={min_recall_fraud}"
        )
    if drop > max_f1_drop:
        failures.append(
            f"{primary_metric} dropped by {drop:.6f} "
            f"(baseline={base_val:.6f} -> candidate={cand_val:.6f}), "
            f"exceeding max_f1_drop={max_f1_drop}"
        )

    return GateEvaluation(
        passed=not failures,
        primary_metric=primary_metric,
        baseline_value=base_val,
        candidate_value=cand_val,
        drop=drop,
        max_f1_drop=max_f1_drop,
        candidate_recall=cand_recall,
        min_f1_fraud=min_f1_fraud,
        min_recall_fraud=min_recall_fraud,
        failures=tuple(failures),
    )


def _format_summary_markdown(
    result: GateEvaluation,
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> str:
    status_badge = "PASSED" if result.passed else "FAILED"
    lines = [
        f"## Fraud Detection Quality Gate: {status_badge}",
        "",
        "| Metric | Baseline | Candidate | Delta (Cand - Base) |",
        "|---|---:|---:|---:|",
    ]
    for metric_name in (
        "f1_fraud",
        "recall_fraud",
        "precision_fraud",
        "f1_weighted",
        "roc_auc",
        "pr_auc",
    ):
        if metric_name in baseline and metric_name in candidate:
            b = baseline[metric_name]
            c = candidate[metric_name]
            lines.append(f"| `{metric_name}` | {b:.6f} | {c:.6f} | {c - b:+.6f} |")

    lines.extend(
        [
            "",
            (
                f"- **Policy (`compare_metrics.py`)**: `max_f1_drop <= {result.max_f1_drop}`, "
                f"`min_f1_fraud >= {result.min_f1_fraud}`, "
                f"`min_recall_fraud >= {result.min_recall_fraud}`"
            ),
            f"- **Observed `{result.primary_metric}` drop**: `{result.drop:.6f}`",
        ]
    )
    if result.failures:
        lines.append("- **Failure reasons**:")
        lines.extend(f"  - {reason}" for reason in result.failures)
    return "\n".join(lines) + "\n"


def _write_github_step_summary(markdown: str) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fp:
            fp.write(markdown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare candidate metrics against baseline under fixed CI quality-gate policy."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to baseline metrics.json (e.g. from main branch).",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Path to candidate metrics.json to evaluate.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to configs/train.yaml to verify no forbidden gate keys were injected.",
    )
    args = parser.parse_args(argv)

    if args.config is not None:
        try:
            assert_train_config_untampered(args.config)
        except ValueError as exc:
            print(f"[quality-gate] FAILED: {exc}", file=sys.stderr)
            _write_github_step_summary(f"## Fraud Detection Quality Gate: FAILED\n\n- {exc}\n")
            return 1

    baseline = _load_metrics(args.baseline)
    candidate = _load_metrics(args.candidate)
    result = evaluate_quality_gate(baseline, candidate)

    summary_md = _format_summary_markdown(result, baseline, candidate)
    print(summary_md)
    _write_github_step_summary(summary_md)

    if not result.passed:
        for reason in result.failures:
            print(f"[quality-gate] FAILED: {reason}", file=sys.stderr)
        return 1

    print("[quality-gate] PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
