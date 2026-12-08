from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterable
from urllib.request import urlretrieve

import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "configs" / "params.yaml"

DEFAULT_CLASS_LABELS = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
]
DEFAULT_IMAGE_SIZE = (224, 224)

logger = logging.getLogger("alzheimer_mlops")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def load_params(params_path: Path | str | None = None) -> dict[str, Any]:
    """Load project configuration from YAML, falling back to empty dict if absent."""
    target = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def get_feature_flag(name: str, default: bool = True) -> bool:
    """Resolve a boolean feature toggle from environment variable or params.yaml."""
    env_key = f"FEATURE_{name.upper()}"
    if env_key in os.environ:
        return os.environ[env_key].strip().lower() in {"1", "true", "yes", "on"}
    params = load_params()
    flags = params.get("feature_flags", {})
    return bool(flags.get(name, default))


def get_model_path(params: dict[str, Any] | None = None) -> Path:
    """Resolve the model path from MODEL_PATH env var or configs/params.yaml."""
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        candidate = Path(env_path)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    cfg = params if params is not None else load_params()
    rel_path = cfg.get("model", {}).get("default_path", "models/alzheimer_final_99.keras")
    candidate = Path(rel_path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def discover_class_labels(dataset_root: Path | None = None) -> list[str]:
    """Discover sorted class directory names or return canonical Alzheimer labels."""
    root = dataset_root or (PROJECT_ROOT / "dataset" / "train")
    if root.exists():
        candidates = sorted(entry.name for entry in root.iterdir() if entry.is_dir())
        if candidates:
            return candidates
    params = load_params()
    configured = params.get("data", {}).get("class_labels")
    if configured:
        return list(configured)
    return list(DEFAULT_CLASS_LABELS)


def get_model_download_url(params: dict[str, Any] | None = None) -> str:
    """Resolve optional remote download URL for the trained Keras model."""
    env_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()
    if env_url:
        return env_url
    cfg = params if params is not None else load_params()
    return str(cfg.get("model", {}).get("download_url", "")).strip()


def ensure_model_file(
    target: Path,
    download_url: str | None = None,
    min_bytes: int = 1_000_000,
) -> Path:
    """Download the model file to `target` if missing and auto-download is enabled."""
    if target.exists():
        return target

    auto_enabled = os.environ.get("ALZHEIMER_AUTO_DOWNLOAD", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    url = (download_url if download_url is not None else get_model_download_url()).strip()
    if not auto_enabled or not url:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_target = target.with_name(f"{target.name}.downloading")
    try:
        emit_structured_log("model_download_started", url=url, target=str(target))
        urlretrieve(url, tmp_target)
        size = tmp_target.stat().st_size
        if size < min_bytes:
            raise ValueError(
                f"Downloaded file ({size} bytes) is smaller than expected ({min_bytes} bytes)"
            )
        tmp_target.replace(target)
        emit_structured_log("model_download_completed", target=str(target), size_bytes=size)
    except Exception as exc:
        if tmp_target.exists():
            tmp_target.unlink(missing_ok=True)
        emit_structured_log("model_download_failed", url=url, error=str(exc))
        raise FileNotFoundError(
            f"Model not found at {target} and download failed from {url}: {exc}"
        ) from exc
    return target


def load_tensorflow():
    """Import TensorFlow lazily so unit tests and non-TF environments degrade gracefully."""
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, exc
    return tf, None


def load_model_and_labels(model_path: Path | None = None):
    """Load the Keras model and align output units with class labels."""
    tf, error = load_tensorflow()
    labels = discover_class_labels()
    if tf is None:
        return None, labels, error

    default_target = get_model_path()
    target = model_path or default_target
    if not target.exists():
        if target.name == default_target.name:
            try:
                ensure_model_file(target)
            except FileNotFoundError as exc:
                return None, labels, exc
        if not target.exists():
            return None, labels, FileNotFoundError(f"Model not found: {target}")

    model = tf.keras.models.load_model(target)
    output_units = getattr(model.layers[-1], "units", len(labels))
    if output_units != len(labels) and output_units > 0:
        labels = labels[:output_units]
    return model, labels, None


def preprocess_image(
    source: str | Path | BinaryIO,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> tuple[Image.Image, np.ndarray]:
    """Load an image, convert to RGB, resize, and normalize pixel values to [0, 1]."""
    try:
        with Image.open(source) as raw_img:
            image = raw_img.convert("RGB").resize(image_size)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid image input: {exc}") from exc

    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {array.shape}")
    return image, np.expand_dims(array, axis=0)


def softmax_topk(probabilities: np.ndarray, labels: Iterable[str]) -> list[tuple[str, float]]:
    """Pair class labels with probabilities and return sorted descending."""
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    label_list = list(labels)
    if probs.size != len(label_list):
        raise ValueError(
            f"Probability count ({probs.size}) does not match labels ({len(label_list)})"
        )
    if np.any(np.isnan(probs)):
        raise ValueError("Model output contains NaN probabilities")

    pairs = [(label, float(score)) for label, score in zip(label_list, probs)]
    return sorted(pairs, key=lambda item: item[1], reverse=True)


def emit_structured_log(event: str, **fields: Any) -> None:
    """Emit a single-line JSON log record for container/ops log aggregation."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "env": os.environ.get("APP_ENV", "local"),
        **fields,
    }
    logger.info(json.dumps(payload, default=str))


class PredictionTracker:
    """Thread-safe in-memory telemetry tracker for MLOps observability."""

    def __init__(self, low_conf_threshold: float = 0.60) -> None:
        self._lock = threading.Lock()
        self.low_conf_threshold = low_conf_threshold
        self.total_predictions = 0
        self.low_confidence_count = 0
        self.class_counts: dict[str, int] = {}
        self.total_latency_ms = 0.0

    def record(self, predicted_class: str, confidence: float, latency_ms: float) -> bool:
        low_conf = confidence < self.low_conf_threshold
        with self._lock:
            self.total_predictions += 1
            if low_conf:
                self.low_confidence_count += 1
            self.class_counts[predicted_class] = self.class_counts.get(predicted_class, 0) + 1
            self.total_latency_ms += latency_ms
        return low_conf

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                self.total_latency_ms / self.total_predictions if self.total_predictions else 0.0
            )
            return {
                "total_predictions": self.total_predictions,
                "low_confidence_count": self.low_confidence_count,
                "low_confidence_threshold": self.low_conf_threshold,
                "average_latency_ms": round(avg_latency, 2),
                "class_counts": dict(self.class_counts),
            }


def predict_image(
    model: Any,
    source: str | Path | BinaryIO,
    labels: list[str],
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    tracker: PredictionTracker | None = None,
    low_conf_threshold: float = 0.60,
) -> dict[str, Any]:
    """Run preprocessing, model inference, ranking, and structured telemetry logging."""
    start = time.perf_counter()
    image, batch = preprocess_image(source, image_size=image_size)
    raw_output = model.predict(batch, verbose=0)
    probs = np.asarray(raw_output[0], dtype=np.float64)
    ranked = softmax_topk(probs, labels)
    latency_ms = (time.perf_counter() - start) * 1000.0

    top_label, top_score = ranked[0]
    low_conf = (
        tracker.record(top_label, top_score, latency_ms)
        if tracker is not None
        else top_score < low_conf_threshold
    )

    emit_structured_log(
        "prediction",
        predicted_class=top_label,
        confidence=round(top_score, 4),
        latency_ms=round(latency_ms, 2),
        low_confidence_alert=low_conf,
    )

    return {
        "image": image,
        "predicted_class": top_label,
        "confidence": round(top_score, 6),
        "ranked_probabilities": [
            {"label": lbl, "probability": round(score, 6)} for lbl, score in ranked
        ],
        "latency_ms": round(latency_ms, 2),
        "low_confidence_alert": low_conf,
    }
