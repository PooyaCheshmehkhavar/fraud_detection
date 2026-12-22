"""Tests for tamper-resistant metric comparison and CI quality gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from fraud_detection.compare_metrics import (
    MAX_F1_DROP,
    assert_train_config_untampered,
    evaluate_quality_gate,
    main,
)


def _write_metrics(path: Path, f1_fraud: float, recall_fraud: float = 0.95) -> Path:
    payload = {
        "metrics": {
            "f1_fraud": f1_fraud,
            "recall_fraud": recall_fraud,
            "precision_fraud": 0.90,
            "f1_weighted": 0.99,
            "roc_auc": 0.995,
            "pr_auc": 0.98,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_quality_gate_passes_within_max_f1_drop() -> None:
    baseline = {"f1_fraud": 0.9367, "recall_fraud": 1.0}
    candidate = {"f1_fraud": 0.9280, "recall_fraud": 0.95}
    res = evaluate_quality_gate(baseline, candidate)
    assert res.passed is True
    assert res.drop == pytest.approx(0.0087)
    assert res.drop <= MAX_F1_DROP


def test_quality_gate_fails_when_f1_drop_exceeds_policy() -> None:
    baseline = {"f1_fraud": 0.9367, "recall_fraud": 1.0}
    candidate = {"f1_fraud": 0.9200, "recall_fraud": 0.95}
    res = evaluate_quality_gate(baseline, candidate)
    assert res.passed is False
    assert any("max_f1_drop" in msg for msg in res.failures)


def test_quality_gate_fails_below_absolute_floors() -> None:
    baseline = {"f1_fraud": 0.71, "recall_fraud": 0.75}
    candidate = {"f1_fraud": 0.695, "recall_fraud": 0.65}
    res = evaluate_quality_gate(baseline, candidate)
    assert res.passed is False
    assert any("min_f1_fraud" in msg for msg in res.failures)
    assert any("min_recall_fraud" in msg for msg in res.failures)


def test_train_yaml_cannot_tamper_with_max_f1_drop(tmp_path: Path) -> None:
    clean_cfg = tmp_path / "clean_train.yaml"
    clean_cfg.write_text(
        yaml.safe_dump({"model": {"type": "svc", "params": {"C": 1.0}}}),
        encoding="utf-8",
    )
    assert_train_config_untampered(clean_cfg)

    tampered_cfg = tmp_path / "tampered_train.yaml"
    tampered_cfg.write_text(
        yaml.safe_dump({"model": {"type": "svc"}, "quality_gate": {"max_f1_drop": 0.50}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Policy violation"):
        assert_train_config_untampered(tampered_cfg)

    base_path = _write_metrics(tmp_path / "base.json", f1_fraud=0.93)
    cand_path = _write_metrics(tmp_path / "cand.json", f1_fraud=0.93)
    exit_code = main(
        [
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_path),
            "--config",
            str(tampered_cfg),
        ]
    )
    assert exit_code == 1


def test_cli_main_pass_and_fail(tmp_path: Path) -> None:
    cfg = tmp_path / "train.yaml"
    cfg.write_text(yaml.safe_dump({"model": {"type": "svc"}}), encoding="utf-8")
    base_path = _write_metrics(tmp_path / "base.json", f1_fraud=0.9367)
    good_cand = _write_metrics(tmp_path / "good.json", f1_fraud=0.9300)
    bad_cand = _write_metrics(tmp_path / "bad.json", f1_fraud=0.8800)

    assert (
        main(
            [
                "--baseline",
                str(base_path),
                "--candidate",
                str(good_cand),
                "--config",
                str(cfg),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--baseline",
                str(base_path),
                "--candidate",
                str(bad_cand),
                "--config",
                str(cfg),
            ]
        )
        == 1
    )
