from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from alzheimer_ml.evaluate import evaluate_model
from alzheimer_ml.inference import PROJECT_ROOT, load_params, load_tensorflow


def validate_metrics(
    metrics_path: Path,
    params_path: Path | None = None,
    min_acc_override: float | None = None,
    min_f1_override: float | None = None,
) -> tuple[bool, list[str]]:
    """Enforce MLOps accuracy and macro-F1 thresholds before promoting a model."""
    if not metrics_path.exists():
        return False, [f"Metrics report not found: {metrics_path}"]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    params = load_params(params_path)
    gate = params.get("quality_gate", {})
    min_acc = float(
        min_acc_override
        if min_acc_override is not None
        else gate.get("min_val_accuracy", 0.90)
    )
    min_f1 = float(
        min_f1_override if min_f1_override is not None else gate.get("min_macro_f1", 0.88)
    )

    val_acc = float(metrics.get("val_accuracy", 0.0))
    macro_f1 = float(metrics.get("macro_f1", 0.0))

    failures: list[str] = []
    if val_acc < min_acc:
        failures.append(f"val_accuracy {val_acc:.4f} < threshold {min_acc:.4f}")
    if macro_f1 < min_f1:
        failures.append(f"macro_f1 {macro_f1:.4f} < threshold {min_f1:.4f}")
    return len(failures) == 0, failures


def run_pr_smoke_validation() -> int:
    """Run real Keras smoke model evaluation on tracked demo MRI images for PR validation."""
    tf, err = load_tensorflow()
    if tf is None:
        print(f"MODEL VALIDATION FAILED: TensorFlow unavailable ({err})")
        return 1

    demo_map = {
        "MildDemented": "mild-demented.jpg",
        "ModerateDemented": "moderate-demented.jpg",
        "NonDemented": "non-demented.jpg",
        "VeryMildDemented": "very-mild-demented.jpg",
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        val_dir = tmp_path / "val"
        for cls_name, filename in demo_map.items():
            cls_dir = val_dir / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(PROJECT_ROOT / "assets" / "demo" / filename, cls_dir / filename)

        real_model = PROJECT_ROOT / "models" / "alzheimer_final_99.keras"
        if real_model.exists():
            model_path = real_model
            min_acc = None
            min_f1 = None
        else:
            model_path = tmp_path / "smoke_model.keras"
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(224, 224, 3)),
                    tf.keras.layers.GlobalAveragePooling2D(),
                    tf.keras.layers.Dense(4, activation="softmax"),
                ]
            )
            model.save(model_path)
            min_acc = 0.0
            min_f1 = 0.0

        metrics_out = tmp_path / "smoke_metrics.json"
        plot_out = tmp_path / "smoke_cm.png"
        summary = evaluate_model(
            val_dir=val_dir,
            model_path=model_path,
            output_metrics=metrics_out,
            output_plot=plot_out,
        )
        passed, failures = validate_metrics(
            metrics_out,
            min_acc_override=min_acc,
            min_f1_override=min_f1,
        )
        if not passed:
            print("PR ML MODEL VALIDATION FAILED:")
            for reason in failures:
                print(f" - {reason}")
            return 1

        print(
            f"PR ML MODEL VALIDATION PASSED "
            f"(samples={summary['num_samples']}, acc={summary['val_accuracy']:.4f})."
        )
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MLOps model quality gate.")
    parser.add_argument(
        "--metrics",
        type=Path,
        default=PROJECT_ROOT / "reports" / "metrics.json",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run end-to-end Keras model evaluation on tracked demo MRI images.",
    )
    args = parser.parse_args()

    if args.smoke:
        sys.exit(run_pr_smoke_validation())

    passed, failures = validate_metrics(args.metrics)
    if not passed:
        print("MODEL QUALITY GATE FAILED:")
        for reason in failures:
            print(f" - {reason}")
        sys.exit(1)

    print("MODEL QUALITY GATE PASSED.")


if __name__ == "__main__":
    main()
