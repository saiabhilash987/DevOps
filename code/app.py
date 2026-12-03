from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alzheimer_ml.inference import (  # noqa: E402
    DEFAULT_IMAGE_SIZE,
    PredictionTracker,
    get_feature_flag,
    get_model_path,
    load_model_and_labels,
    load_params,
    predict_image,
)

try:
    import streamlit as st
except ModuleNotFoundError as exc:  # pragma: no cover - UI dependency missing in some environments
    raise SystemExit(
        "Streamlit is required to run this app. Install the dependencies from requirements.txt."
    ) from exc


st.set_page_config(
    page_title="Alzheimer MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PARAMS = load_params()
MODEL_PATH = get_model_path(PARAMS)
IMAGE_SIZE = tuple(PARAMS.get("data", {}).get("image_size", list(DEFAULT_IMAGE_SIZE)))
LOW_CONF_THRESHOLD = float(PARAMS.get("quality_gate", {}).get("low_confidence_threshold", 0.60))
APP_ENV = os.environ.get("APP_ENV", "local")
MODEL_VERSION = os.environ.get("MODEL_VERSION", PARAMS.get("project", {}).get("version", "1.0.0"))
FLAG_CLINICAL_BANNER = get_feature_flag("clinical_risk_banner", True)
FLAG_OPS_TELEMETRY = get_feature_flag("ops_telemetry_panel", True)

if "prediction_tracker" not in st.session_state:
    st.session_state["prediction_tracker"] = PredictionTracker(
        low_conf_threshold=LOW_CONF_THRESHOLD
    )
TRACKER: PredictionTracker = st.session_state["prediction_tracker"]


@st.cache_resource(show_spinner=False)
def cached_load_model():
    return load_model_and_labels(MODEL_PATH)


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def render_metric_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    :root {
        --bg: #07111f;
        --bg-soft: #0d1b2a;
        --panel: rgba(11, 24, 40, 0.78);
        --panel-strong: #10253a;
        --line: rgba(152, 187, 218, 0.16);
        --text: #ecf4ff;
        --muted: #9ab0c7;
        --accent: #4fd1c5;
        --accent-2: #7dd3fc;
        --warning: #fbbf24;
        --danger: #fb7185;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(79, 209, 197, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(125, 211, 252, 0.14), transparent 22%),
            linear-gradient(180deg, var(--bg) 0%, #091420 45%, #07111f 100%);
        color: var(--text);
    }

    .hero {
        padding: 1.25rem 1.4rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(14, 30, 49, 0.95), rgba(7, 17, 31, 0.72));
        box-shadow: 0 24px 80px rgba(0, 0, 0, 0.26);
        margin-bottom: 1rem;
    }

    .eyebrow {
        color: var(--accent-2);
        letter-spacing: 0.18em;
        text-transform: uppercase;
        font-size: 0.74rem;
        margin-bottom: 0.45rem;
        font-weight: 700;
    }

    .hero h1 {
        font-size: clamp(2.0rem, 3.6vw, 4.0rem);
        line-height: 0.95;
        margin: 0;
        color: var(--text);
        font-weight: 800;
    }

    .hero p {
        max-width: 62rem;
        color: var(--muted);
        font-size: 1rem;
        margin-top: 0.8rem;
        margin-bottom: 0;
    }

    .metric-card, .panel, section[data-testid="stSidebar"] > div {
        border: 1px solid var(--line);
        border-radius: 22px;
        background: var(--panel);
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.18);
    }

    .metric-card {
        padding: 1rem 1.1rem;
        min-height: 110px;
    }

    .metric-title {
        color: var(--muted);
        font-size: 0.84rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.4rem;
        font-weight: 700;
    }

    .metric-value {
        color: var(--text);
        font-size: 1.55rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .metric-subtitle {
        color: var(--muted);
        font-size: 0.88rem;
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 800;
        margin: 0 0 0.75rem;
        color: var(--text);
    }

    .prediction-banner {
        padding: 1rem 1.15rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(79, 209, 197, 0.18), rgba(125, 211, 252, 0.16));
        border: 1px solid rgba(125, 211, 252, 0.18);
        margin-top: 0.8rem;
    }

    .prediction-label {
        font-size: 0.82rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.25rem;
    }

    .prediction-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: var(--text);
    }

    .risk-tag {
        display: inline-block;
        padding: 0.38rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 800;
        margin-top: 0.5rem;
    }

    .risk-low { background: rgba(79, 209, 197, 0.16); color: #8cf4e5; }
    .risk-medium { background: rgba(251, 191, 36, 0.16); color: #fde68a; }
    .risk-high { background: rgba(251, 113, 133, 0.16); color: #fda4af; }

    .sidebar-note {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.55;
    }

    .block-container {
        padding-top: 0.6rem;
        padding-bottom: 0.6rem;
    }

    .stFileUploader label, .stSelectbox label, .stRadio label {
        color: var(--text) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model, labels, model_error = cached_load_model()

st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">
            Clinical AI &amp; MLOps Platform • ENV: {APP_ENV.upper()} • v{MODEL_VERSION}
        </div>
        <h1>Alzheimer MRI Classification Studio</h1>
        <p>
            Upload an MRI scan to estimate dementia staging with confidence scores,
            structured telemetry, and CI/CD-verified model serving across Staging and Production.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

view_options = ["Prediction", "Model overview"]
if FLAG_OPS_TELEMETRY:
    view_options.append("Ops & MLOps Telemetry")

with st.sidebar:
    st.markdown("### Project Controls")
    uploaded_file = st.file_uploader(
        "Upload MRI image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="Use a single brain MRI image for prediction.",
    )
    view_mode = st.radio("View mode", view_options, index=0)
    st.markdown(
        "<div class='sidebar-note'>Expected input: RGB image resized to 224x224 "
        "and rescaled to [0, 1].</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Runtime Status")
    if model_error is None:
        st.success(f"Model loaded ({APP_ENV})")
        st.caption(f"{MODEL_PATH.name} • v{MODEL_VERSION}")
    else:
        st.warning("Model could not be loaded in this environment")
        st.caption(str(model_error))

metric_cols = st.columns(4)
with metric_cols[0]:
    render_metric_card(
        "Input size", f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}", "EfficientNetB0 pipeline"
    )
with metric_cols[1]:
    render_metric_card("Classes", f"{len(labels)}", ", ".join(labels))
with metric_cols[2]:
    render_metric_card("Model version", f"v{MODEL_VERSION}", MODEL_PATH.name)
with metric_cols[3]:
    render_metric_card("Environment", APP_ENV.upper(), "Docker + Ansible CD target")

if view_mode == "Model overview":
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        render_section_title("Project Summary")
        st.write(
            "This MLOps-enabled service pairs an EfficientNetB0 transfer-learning classifier "
            "with a FastAPI REST API, automated pytest/Newman/SonarQube/OWASP ZAP quality "
            "gates, and Ansible + Docker delivery."
        )
        st.markdown("- EfficientNetB0 backbone with 2-phase fine-tuning")
        st.markdown("- Dual serving: Streamlit Studio + FastAPI `/predict` endpoint")
        st.markdown("- Feature toggles controlled via `FEATURE_*` environment variables")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        render_section_title("Active Feature Toggles")
        st.json(
            {
                "FEATURE_CLINICAL_RISK_BANNER": FLAG_CLINICAL_BANNER,
                "FEATURE_OPS_TELEMETRY_PANEL": FLAG_OPS_TELEMETRY,
                "APP_ENV": APP_ENV,
                "MODEL_PATH": str(MODEL_PATH),
            }
        )
        st.markdown("</div>", unsafe_allow_html=True)
elif view_mode == "Ops & MLOps Telemetry":
    snap = TRACKER.snapshot()
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        render_section_title("Live Session Telemetry")
        st.json(snap)
        if snap["low_confidence_count"] > 0:
            st.warning(
                f"{snap['low_confidence_count']} prediction(s) fell below "
                f"{LOW_CONF_THRESHOLD:.0%} and were flagged for human review / drift monitoring."
            )
        st.markdown("</div>", unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        render_section_title("Latest Evaluation Gate Report")
        metrics_file = PROJECT_ROOT / "reports" / "metrics.json"
        if metrics_file.exists():
            report_data = json.loads(metrics_file.read_text(encoding="utf-8"))
            st.metric("Validation Accuracy", f"{report_data.get('val_accuracy', 0):.2%}")
            st.metric("Macro F1", f"{report_data.get('macro_f1', 0):.2%}")
            st.caption(f"Evaluated at: {report_data.get('evaluated_at', 'N/A')}")
        else:
            st.info("Run `python -m alzheimer_ml.evaluate` to generate `reports/metrics.json`.")
        st.markdown("</div>", unsafe_allow_html=True)
else:
    if uploaded_file is None:
        st.markdown('<div class="panel" style="padding: 1.2rem;">', unsafe_allow_html=True)
        render_section_title("Ready for prediction")
        st.write(
            "Upload an MRI image from `assets/demo/` or `dataset/val/` to see the "
            "classification result, confidence ranking, and structured telemetry."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    elif model is None:
        st.error(
            "TensorFlow or the saved model is not available in this Python environment. "
            "Run via `code\\venv\\Scripts\\python.exe` or Docker Compose."
        )
        with st.expander("Environment details", expanded=False):
            st.write(f"Model path: {MODEL_PATH}")
            st.write(f"Detected labels: {labels}")
            st.write(f"Load error: {model_error}")
    else:
        result = predict_image(
            model=model,
            source=uploaded_file,
            labels=labels,
            image_size=IMAGE_SIZE,
            tracker=TRACKER,
            low_conf_threshold=LOW_CONF_THRESHOLD,
        )
        top_label = result["predicted_class"]
        top_score = result["confidence"]
        ranked = [(item["label"], item["probability"]) for item in result["ranked_probabilities"]]

        insight = "low"
        if top_score >= 0.75:
            insight = "high"
        elif top_score >= 0.50:
            insight = "medium"

        display_col, result_col = st.columns([1, 1.05], gap="large")
        with display_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            render_section_title("Uploaded MRI")
            st.image(result["image"], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with result_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            render_section_title("Prediction Result")
            risk_badge = (
                f'<div class="risk-tag risk-{insight}">{top_score * 100:.1f}% confidence</div>'
                if FLAG_CLINICAL_BANNER
                else ""
            )
            st.markdown(
                f"""
                <div class="prediction-banner">
                    <div class="prediction-label">Top prediction</div>
                    <div class="prediction-value">{top_label}</div>
                    {risk_badge}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Inference latency: {result['latency_ms']:.1f} ms")
            if result["low_confidence_alert"]:
                st.warning("Low confidence prediction — flagged in MLOps telemetry for review.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div style="height: 0.3rem;"></div>', unsafe_allow_html=True)
        prob_col, table_col = st.columns([1.15, 0.85], gap="large")

        with prob_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            render_section_title("Confidence Distribution")
            chart_df = {label: [float(score)] for label, score in ranked}
            st.bar_chart(chart_df, horizontal=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with table_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            render_section_title("Ranked Classes")
            st.dataframe(
                {
                    "Class": [label for label, _ in ranked],
                    "Confidence": [f"{score * 100:.2f}%" for _, score in ranked],
                },
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div style="margin-top: 1rem; padding: 0.9rem 1rem;
                border-top: 1px solid rgba(152, 187, 218, 0.14); color: #9ab0c7;">
        Alzheimer MRI Classification • Extended DevOps &amp; MLOps CI/CD Pipeline.
    </div>
    """,
    unsafe_allow_html=True,
)
