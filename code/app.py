from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

try:
    import streamlit as st
except ModuleNotFoundError as exc:  # pragma: no cover - UI dependency missing in some environments
    raise SystemExit(
        "Streamlit is required to run this app. Install the dependencies from requirements.txt."
    ) from exc


APP_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APP_ROOT.parent
MODEL_PATH = PROJECT_ROOT / "models" / "alzheimer_final_99.keras"
DATASET_ROOT = PROJECT_ROOT / "dataset" / "train"
IMAGE_SIZE = (224, 224)

CLASS_LABELS = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]


st.set_page_config(
    page_title="Alzheimer MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_tensorflow():
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - depends on environment
        return None, exc
    return tf, None


def _discover_class_labels() -> list[str]:
    if DATASET_ROOT.exists():
        candidates = [entry.name for entry in DATASET_ROOT.iterdir() if entry.is_dir()]
        if candidates:
            return sorted(candidates)
    return CLASS_LABELS


@st.cache_resource(show_spinner=False)
def load_model_and_labels():
    tf, error = _load_tensorflow()
    if tf is None:
        return None, _discover_class_labels(), error

    if not MODEL_PATH.exists():
        return None, _discover_class_labels(), FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)
    labels = _discover_class_labels()
    output_units = getattr(model.layers[-1], "units", len(labels))
    if output_units == len(labels):
        return model, labels, None

    if output_units == 4:
        return model, labels[:4], None

    return model, labels, None


def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return image, np.expand_dims(array, axis=0)


def softmax_topk(probabilities: np.ndarray, labels: Iterable[str]) -> list[tuple[str, float]]:
    pairs = list(zip(labels, probabilities.tolist()))
    return sorted(pairs, key=lambda item: item[1], reverse=True)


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
        font-size: clamp(2.2rem, 4vw, 4.6rem);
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

    .stDataFrame, .stTable {
        border-radius: 18px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


model, labels, model_error = load_model_and_labels()

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Clinical AI interface</div>
        <h1>Alzheimer MRI Classification Studio</h1>
        <p>
            Upload an MRI scan and the trained model will estimate the class with confidence scores,
            a ranked probability view, and a clean clinical dashboard designed for project demos.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Project Controls")
    uploaded_file = st.file_uploader(
        "Upload MRI image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="Use a single brain MRI image for prediction.",
    )
    view_mode = st.radio("View mode", ["Prediction", "Model overview"], index=0)
    st.markdown(
        "<div class='sidebar-note'>The model expects an RGB image resized to 224×224 and normalized to the 0–1 range.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Status")
    if model_error is None:
        st.success("Model loaded successfully")
        st.caption(f"{MODEL_PATH.name}")
    else:
        st.warning("Model could not be loaded in this environment")
        st.caption(str(model_error))


metric_cols = st.columns(4)
with metric_cols[0]:
    render_metric_card("Input size", "224 × 224", "Matches the EfficientNet training pipeline")
with metric_cols[1]:
    render_metric_card("Classes", f"{len(labels)}", ", ".join(labels))
with metric_cols[2]:
    render_metric_card("Model file", MODEL_PATH.name, "Saved Keras archive")
with metric_cols[3]:
    render_metric_card("Pipeline", "Normalized RGB", "Rescale to 0–1 before inference")

if view_mode == "Model overview":
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Project Summary</div>', unsafe_allow_html=True)
        st.write(
            "This interface packages the final Alzheimer MRI classifier into a presentation-ready dashboard. "
            "It is intended to make the model easy to demonstrate, inspect, and compare with class probabilities."
        )
        st.markdown("- EfficientNetB0 backbone with fine-tuning")
        st.markdown("- 4-way softmax output for dementia staging")
        st.markdown("- Designed for fast local demo and project presentation")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Deployment Notes</div>', unsafe_allow_html=True)
        st.write(
            "If TensorFlow is unavailable in the current interpreter, install the dependencies in a Python 3.12 environment. "
            "The UI itself remains usable and will display a clear environment status."
        )
        st.markdown("</div>", unsafe_allow_html=True)
else:
    if uploaded_file is None:
        st.markdown('<div class="panel" style="padding: 1.2rem;">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Ready for prediction</div>', unsafe_allow_html=True)
        st.write(
            "Upload an MRI image to see the classification result, confidence ranking, and an annotated summary."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    elif model is None:
        st.error(
            "TensorFlow or the saved model is not available in this Python environment. "
            "Install the requirements in a compatible Python 3.12 environment and rerun the app."
        )
        with st.expander("Environment details", expanded=False):
            st.write(f"Model path: {MODEL_PATH}")
            st.write(f"Detected labels: {labels}")
            st.write(f"Load error: {model_error}")
    else:
        image, batch = preprocess_image(uploaded_file)
        prediction = model.predict(batch, verbose=0)[0]
        ranked = softmax_topk(np.asarray(prediction), labels)
        top_label, top_score = ranked[0]

        insight = "low"
        if top_score >= 0.75:
            insight = "high"
        elif top_score >= 0.5:
            insight = "medium"

        display_col, result_col = st.columns([1, 1.05], gap="large")

        with display_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Uploaded MRI</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with result_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="prediction-banner">
                    <div class="prediction-label">Top prediction</div>
                    <div class="prediction-value">{top_label}</div>
                    <div class="risk-tag risk-{insight}">{top_score * 100:.1f}% confidence</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "This result is generated from the trained Keras model after resizing the input image to 224×224."
            )
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div style="height: 0.3rem;"></div>', unsafe_allow_html=True)
        prob_col, table_col = st.columns([1.15, 0.85], gap="large")

        with prob_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Confidence Distribution</div>', unsafe_allow_html=True)
            chart_df = {label: [float(score)] for label, score in ranked}
            st.bar_chart(chart_df, horizontal=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with table_col:
            st.markdown('<div class="panel" style="padding: 1.1rem;">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Ranked Classes</div>', unsafe_allow_html=True)
            st.dataframe(
                {
                    "Class": [label for label, _ in ranked],
                    "Confidence": [f"{score * 100:.2f}%" for _, score in ranked],
                },
                use_container_width=True,
                hide_index=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)


st.markdown(
    """
    <div style="margin-top: 1rem; padding: 0.9rem 1rem; border-top: 1px solid rgba(152, 187, 218, 0.14); color: #9ab0c7;">
        Built for the final Alzheimer MRI project. The interface is intentionally clean and presentation-ready.
    </div>
    """,
    unsafe_allow_html=True,
)