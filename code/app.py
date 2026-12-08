from __future__ import annotations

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
    page_title="Alzheimer MRI Classification Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

for _secret_key in ("MODEL_DOWNLOAD_URL", "APP_ENV", "MODEL_VERSION"):
    if _secret_key not in os.environ:
        try:
            _secret_val = st.secrets.get(_secret_key)
        except Exception:
            _secret_val = None
        if _secret_val:
            os.environ[_secret_key] = str(_secret_val)

PARAMS = load_params()
MODEL_PATH = get_model_path(PARAMS)
IMAGE_SIZE = tuple(PARAMS.get("data", {}).get("image_size", list(DEFAULT_IMAGE_SIZE)))
LOW_CONF_THRESHOLD = float(PARAMS.get("quality_gate", {}).get("low_confidence_threshold", 0.60))
APP_ENV = os.environ.get("APP_ENV", "local")
MODEL_VERSION = os.environ.get("MODEL_VERSION", PARAMS.get("project", {}).get("version", "1.0.0"))
FLAG_CLINICAL_BANNER = get_feature_flag("clinical_risk_banner", True)

DEMO_SAMPLES = [
    ("Non-Demented", PROJECT_ROOT / "assets" / "demo" / "non-demented.jpg"),
    ("Very Mild", PROJECT_ROOT / "assets" / "demo" / "very-mild-demented.jpg"),
    ("Mild Demented", PROJECT_ROOT / "assets" / "demo" / "mild-demented.jpg"),
    ("Moderate", PROJECT_ROOT / "assets" / "demo" / "moderate-demented.jpg"),
]

if "prediction_tracker" not in st.session_state:
    st.session_state["prediction_tracker"] = PredictionTracker(
        low_conf_threshold=LOW_CONF_THRESHOLD
    )
TRACKER: PredictionTracker = st.session_state["prediction_tracker"]


@st.cache_resource(show_spinner=False)
def cached_load_model():
    return load_model_and_labels(MODEL_PATH)


def render_section_title(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-head"><div class="section-title">{title}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    :root {
        --bg: #050d1a;
        --panel: rgba(13, 27, 46, 0.72);
        --panel-border: rgba(125, 211, 252, 0.16);
        --text: #f0f6ff;
        --muted: #93abc7;
        --accent: #2dd4bf;
        --accent-2: #38bdf8;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(900px 420px at 8% -5%, rgba(45, 212, 191, 0.16), transparent 60%),
            radial-gradient(800px 420px at 92% 0%, rgba(56, 189, 248, 0.15), transparent 60%),
            linear-gradient(180deg, #061020 0%, #050d1a 100%);
        color: var(--text);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"], [data-testid="collapsedControl"],
    header[data-testid="stHeader"] {
        display: none;
    }

    .hero {
        position: relative;
        padding: 2rem 2.1rem 1.8rem;
        border-radius: 26px;
        border: 1px solid rgba(125, 211, 252, 0.22);
        background: linear-gradient(135deg, rgba(16, 36, 62, 0.92), rgba(7, 17, 32, 0.86));
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35),
                    inset 0 1px 0 rgba(255, 255, 255, 0.06);
        margin-bottom: 1.5rem;
    }

    .hero-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }

    .eyebrow {
        color: var(--accent-2);
        letter-spacing: 0.18em;
        text-transform: uppercase;
        font-size: 0.74rem;
        font-weight: 800;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.32rem 0.8rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        border: 1px solid rgba(45, 212, 191, 0.32);
        background: rgba(45, 212, 191, 0.10);
        color: #99f6e4;
    }

    .status-pill.offline {
        border-color: rgba(251, 113, 133, 0.35);
        background: rgba(251, 113, 133, 0.12);
        color: #fecdd3;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #2dd4bf;
        box-shadow: 0 0 8px #2dd4bf;
    }

    .status-pill.offline .status-dot {
        background: #fb7185;
        box-shadow: 0 0 8px #fb7185;
    }

    .hero h1 {
        font-size: clamp(2rem, 3.6vw, 3.3rem);
        line-height: 1.06;
        margin: 0;
        font-weight: 800;
        background: linear-gradient(95deg, #ffffff 0%, #bae6fd 55%, #5eead4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero p {
        max-width: 54rem;
        color: var(--muted);
        font-size: 1rem;
        line-height: 1.55;
        margin-top: 0.75rem;
        margin-bottom: 0;
    }

    .section-head {
        margin-bottom: 0.65rem;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 800;
        color: var(--text);
        letter-spacing: -0.01em;
    }

    .section-sub {
        font-size: 0.86rem;
        color: var(--muted);
        margin-top: 0.18rem;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: rgba(13, 28, 48, 0.72) !important;
        border: 1.5px dashed rgba(56, 189, 248, 0.42) !important;
        border-radius: 20px !important;
        padding: 1.35rem 1.2rem !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent) !important;
        background: rgba(17, 37, 64, 0.88) !important;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.55rem;
    }

    .chip {
        font-size: 0.74rem;
        font-weight: 700;
        color: #bae6fd;
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.22);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }

    .stButton > button {
        width: 100%;
        border-radius: 14px;
        border: 1px solid rgba(125, 211, 252, 0.24);
        background: rgba(15, 32, 56, 0.85);
        color: var(--text);
        font-weight: 700;
        padding: 0.52rem 0.75rem;
        transition: all 0.18s ease;
    }

    .stButton > button:hover {
        border-color: var(--accent);
        background: rgba(45, 212, 191, 0.15);
        color: #ffffff;
        transform: translateY(-1px);
    }

    .prediction-banner {
        padding: 1.35rem 1.4rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(45, 212, 191, 0.16), rgba(56, 189, 248, 0.14));
        border: 1px solid rgba(94, 234, 212, 0.28);
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.22);
        margin-bottom: 0.75rem;
    }

    .prediction-label {
        font-size: 0.78rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .prediction-value {
        font-size: 1.95rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
    }

    .meta-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.75rem;
    }

    .risk-tag {
        display: inline-block;
        padding: 0.36rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 800;
    }

    .risk-low { background: rgba(45, 212, 191, 0.18); color: #99f6e4; }
    .risk-medium { background: rgba(251, 191, 36, 0.18); color: #fde68a; }
    .risk-high { background: rgba(251, 113, 133, 0.20); color: #fecdd3; }

    .latency-tag {
        display: inline-block;
        padding: 0.36rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: rgba(148, 163, 184, 0.14);
        color: #cbd5e1;
    }

    .footer-bar {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(152, 187, 218, 0.14);
        color: #7e97b4;
        font-size: 0.85rem;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if MODEL_PATH.exists():
    model, labels, model_error = cached_load_model()
else:
    with st.spinner("Loading AI model weights (first boot download)..."):
        model, labels, model_error = cached_load_model()
status_cls = "status-pill" if model_error is None else "status-pill offline"
status_txt = "Model Ready" if model_error is None else "Model Unavailable"

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-top">
            <div class="eyebrow">Neuroimaging AI • {APP_ENV.upper()} • v{MODEL_VERSION}</div>
            <div class="{status_cls}"><span class="status-dot"></span>{status_txt}</div>
        </div>
        <h1>Alzheimer MRI Classification Studio</h1>
        <p>
            Upload a brain MRI scan or pick a sample below to inspect stage predictions,
            ranked class probabilities, and real-time inference confidence.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

upload_col, sample_col = st.columns([1.35, 1], gap="large")

with upload_col:
    render_section_title(
        "Upload MRI Scan",
        "Drag and drop a brain MRI image for instant 4-stage classification.",
    )
    uploaded_file = st.file_uploader(
        "Upload MRI image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        label_visibility="collapsed",
    )
    st.markdown(
        """
        <div class="chip-row">
            <span class="chip">PNG / JPG / WEBP</span>
            <span class="chip">224 x 224 RGB</span>
            <span class="chip">EfficientNetB0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with sample_col:
    render_section_title(
        "Quick Sample Scans",
        "Test immediately using built-in reference MRI scans.",
    )
    available_samples = [(lbl, p) for lbl, p in DEMO_SAMPLES if p.exists()]
    if available_samples:
        grid_cols = st.columns(2, gap="small")
        for idx, (sample_label, sample_path) in enumerate(available_samples):
            with grid_cols[idx % 2]:
                if st.button(sample_label, key=f"sample_{idx}"):
                    st.session_state["selected_sample"] = str(sample_path)
                    st.session_state["selected_sample_name"] = sample_label
    if st.session_state.get("selected_sample"):
        if st.button("Clear sample selection", key="clear_sample"):
            st.session_state.pop("selected_sample", None)
            st.session_state.pop("selected_sample_name", None)
            st.rerun()

active_source = uploaded_file
source_caption = uploaded_file.name if uploaded_file is not None else None
if active_source is None and st.session_state.get("selected_sample"):
    candidate = Path(st.session_state["selected_sample"])
    if candidate.exists():
        active_source = candidate
        source_caption = f"Sample: {st.session_state.get('selected_sample_name', candidate.name)}"

if active_source is not None and model is None:
    st.error(
        "TensorFlow or the saved model is not available in this Python environment. "
        "Run via `code\\venv\\Scripts\\python.exe` or Docker Compose."
    )
    with st.expander("Environment details", expanded=False):
        st.write(f"Model path: {MODEL_PATH}")
        st.write(f"Detected labels: {labels}")
        st.write(f"Load error: {model_error}")
elif active_source is not None:
    result = predict_image(
        model=model,
        source=active_source,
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

    st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
    display_col, result_col = st.columns([1, 1.15], gap="large")

    with display_col:
        render_section_title("Input MRI Scan", source_caption or "")
        st.image(result["image"], use_container_width=True)

    with result_col:
        render_section_title("Classification Summary")
        risk_badge = (
            f'<span class="risk-tag risk-{insight}">{top_score * 100:.1f}% confidence</span>'
            if FLAG_CLINICAL_BANNER
            else ""
        )
        st.markdown(
            f"""
            <div class="prediction-banner">
                <div class="prediction-label">Predicted Stage</div>
                <div class="prediction-value">{top_label}</div>
                <div class="meta-pills">
                    {risk_badge}
                    <span class="latency-tag">Latency: {result['latency_ms']:.1f} ms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["low_confidence_alert"]:
            st.warning("Low confidence prediction — recommended for clinical review.")

        render_section_title("Class Probabilities")
        st.dataframe(
            {
                "Stage": [label for label, _ in ranked],
                "Probability": [round(score * 100, 2) for _, score in ranked],
            },
            column_config={
                "Stage": st.column_config.TextColumn("Stage"),
                "Probability": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
            },
            use_container_width=True,
            hide_index=True,
        )

    st.markdown('<div style="height: 0.4rem;"></div>', unsafe_allow_html=True)
    render_section_title("Probability Distribution")
    chart_df = {label: [float(score)] for label, score in ranked}
    st.bar_chart(chart_df, horizontal=True)

st.markdown(
    """
    <div class="footer-bar">
        <span>Alzheimer MRI Classification</span>
        <span>4-Class EfficientNetB0 Inference</span>
    </div>
    """,
    unsafe_allow_html=True,
)
