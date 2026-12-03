from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from alzheimer_ml.inference import (
    DEFAULT_IMAGE_SIZE,
    PROJECT_ROOT,
    get_model_path,
    load_model_and_labels,
    load_params,
)


def evaluate_model(
    val_dir: Path | None = None,
    model_path: Path | None = None,
    output_metrics: Path | None = None,
    output_plot: Path | None = None,
) -> dict:
    """Evaluate a saved Keras model on a directory dataset and write JSON + plot artifacts."""
    params = load_params()
    target_val = val_dir or (PROJECT_ROOT / params.get("data", {}).get("val_dir", "dataset/val"))
    target_model = model_path or get_model_path(params)
    metrics_file = output_metrics or (PROJECT_ROOT / "reports" / "metrics.json")
    plot_file = output_plot or (PROJECT_ROOT / "confusion matrix.png")

    if not target_val.exists():
        raise FileNotFoundError(f"Validation dataset directory not found: {target_val}")

    model, _, err = load_model_and_labels(target_model)
    if model is None:
        raise RuntimeError(f"Unable to load model ({target_model}): {err}")

    import tensorflow as tf

    image_size = tuple(params.get("data", {}).get("image_size", list(DEFAULT_IMAGE_SIZE)))
    batch_size = int(params.get("data", {}).get("batch_size", 32))

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255.0)
    val_gen = datagen.flow_from_directory(
        target_val,
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    class_names = [k for k, _ in sorted(val_gen.class_indices.items(), key=lambda x: x[1])]

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(target_model),
        "val_dir": str(target_val),
        "num_samples": int(len(y_true)),
        "val_accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "classes": class_names,
        "classification_report": report_dict,
    }
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Alzheimer MRI Confusion Matrix (Acc: {acc:.2%})",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)

    print(f"Validation Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(f"Saved metrics to {metrics_file} and plot to {plot_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Alzheimer MRI Keras model.")
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()
    evaluate_model(val_dir=args.val_dir, model_path=args.model_path)


if __name__ == "__main__":
    main()
