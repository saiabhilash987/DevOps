from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from alzheimer_ml.inference import PROJECT_ROOT, load_params


def validate_metrics(metrics_path: Path, params_path: Path | None = None) -> tuple[bool, list[str]]:
    """Enforce MLOps accuracy and macro-F1 thresholds before promoting a model."""
    if not metrics_path.exists():
        return False, [f"Metrics report not found: {metrics_path}"]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    params = load_params(params_path)
    gate = params.get("quality_gate", {})
    min_acc = float(gate.get("min_val_accuracy", 0.90))
    min_f1 = float(gate.get("min_macro_f1", 0.88))

    val_acc = float(metrics.get("val_accuracy", 0.0))
    macro_f1 = float(metrics.get("macro_f1", 0.0))

    failures: list[str] = []
    if val_acc < min_acc:
        failures.append(f"val_accuracy {val_acc:.4f} < threshold {min_acc:.4f}")
    if macro_f1 < min_f1:
        failures.append(f"macro_f1 {macro_f1:.4f} < threshold {min_f1:.4f}")
    return len(failures) == 0, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MLOps model quality gate.")
    parser.add_argument(
        "--metrics",
        type=Path,
        default=PROJECT_ROOT / "reports" / "metrics.json",
    )
    args = parser.parse_args()

    passed, failures = validate_metrics(args.metrics)
    if not passed:
        print("MODEL QUALITY GATE FAILED:")
        for reason in failures:
            print(f" - {reason}")
        sys.exit(1)

    print("MODEL QUALITY GATE PASSED.")


if __name__ == "__main__":
    main()
