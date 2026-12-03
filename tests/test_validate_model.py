from __future__ import annotations

import json
from pathlib import Path

from tests.validate_model import validate_metrics


def test_quality_gate_passes_above_threshold(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        json.dumps({"val_accuracy": 0.96, "macro_f1": 0.95}),
        encoding="utf-8",
    )
    passed, failures = validate_metrics(metrics_file)
    assert passed is True
    assert failures == []


def test_quality_gate_fails_below_threshold(tmp_path: Path) -> None:
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        json.dumps({"val_accuracy": 0.70, "macro_f1": 0.65}),
        encoding="utf-8",
    )
    passed, failures = validate_metrics(metrics_file)
    assert passed is False
    assert len(failures) == 2
