from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from alzheimer_ml.inference import (
    DEFAULT_IMAGE_SIZE,
    PredictionTracker,
    discover_class_labels,
    emit_structured_log,
    get_feature_flag,
    get_model_path,
    load_model_and_labels,
    load_params,
    predict_image,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB guard against oversized payloads


def _build_initial_state() -> dict[str, Any]:
    params = load_params()
    threshold = float(params.get("quality_gate", {}).get("low_confidence_threshold", 0.60))
    image_size = tuple(params.get("data", {}).get("image_size", list(DEFAULT_IMAGE_SIZE)))
    return {
        "params": params,
        "model": None,
        "labels": discover_class_labels(),
        "model_error": None,
        "model_path": get_model_path(params),
        "image_size": image_size,
        "tracker": PredictionTracker(low_conf_threshold=threshold),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if app.state.ml.get("model") is None:
        model, labels, err = load_model_and_labels(app.state.ml["model_path"])
        app.state.ml["model"] = model
        app.state.ml["labels"] = labels
        app.state.ml["model_error"] = str(err) if err else None
        if model is not None:
            image_size = app.state.ml["image_size"]
            warmup_batch = np.zeros((1, image_size[0], image_size[1], 3), dtype=np.float32)
            model.predict(warmup_batch, verbose=0)
        emit_structured_log(
            "api_startup",
            model_loaded=model is not None,
            model_path=str(app.state.ml["model_path"]),
            error=app.state.ml["model_error"],
        )
    yield


def create_app(custom_model: Any = None, custom_labels: list[str] | None = None) -> FastAPI:
    """Create the FastAPI application; allows injecting a mock model in tests."""
    application = FastAPI(
        title="Alzheimer MRI Classification API",
        version=os.environ.get("MODEL_VERSION", "1.0.0"),
        description="MLOps REST inference service for 4-class Alzheimer MRI classification.",
        lifespan=lifespan,
    )
    application.state.ml = _build_initial_state()
    if custom_model is not None:
        application.state.ml["model"] = custom_model
        application.state.ml["model_error"] = None
    if custom_labels is not None:
        application.state.ml["labels"] = custom_labels

    @application.get("/health")
    def health() -> dict[str, Any]:
        state = application.state.ml
        return {
            "status": "ok",
            "environment": os.environ.get("APP_ENV", "local"),
            "model_loaded": state["model"] is not None,
            "model_version": os.environ.get("MODEL_VERSION", "1.0.0"),
        }

    @application.get("/model/info")
    def model_info() -> dict[str, Any]:
        state = application.state.ml
        return {
            "model_file": state["model_path"].name,
            "model_version": os.environ.get("MODEL_VERSION", "1.0.0"),
            "classes": state["labels"],
            "input_size": list(state["image_size"]),
            "model_loaded": state["model"] is not None,
            "feature_flags": {
                "clinical_risk_banner": get_feature_flag("clinical_risk_banner", True),
                "ops_telemetry_panel": get_feature_flag("ops_telemetry_panel", True),
            },
        }

    @application.get("/metrics")
    def metrics() -> dict[str, Any]:
        tracker: PredictionTracker = application.state.ml["tracker"]
        return {
            "environment": os.environ.get("APP_ENV", "local"),
            "model_version": os.environ.get("MODEL_VERSION", "1.0.0"),
            **tracker.snapshot(),
        }

    @application.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
        state = application.state.ml
        if state["model"] is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model not available: {state['model_error'] or 'not loaded'}",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit")

        try:
            result = predict_image(
                model=state["model"],
                source=io.BytesIO(raw_bytes),
                labels=state["labels"],
                image_size=state["image_size"],
                tracker=state["tracker"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "filename": file.filename,
            "environment": os.environ.get("APP_ENV", "local"),
            "model_version": os.environ.get("MODEL_VERSION", "1.0.0"),
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "ranked_probabilities": result["ranked_probabilities"],
            "latency_ms": result["latency_ms"],
            "low_confidence_alert": result["low_confidence_alert"],
        }

    return application


app = create_app()
