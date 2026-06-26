import streamlit as st
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2

from model import load_model, predict, preprocess_image, DEVICE, IMG_SIZE

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pneumonia Detector",
    page_icon="🫁",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background-color: #0f1117; }

    .hero {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }
    .hero h1 {
        font-size: 2.4rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin-bottom: 0.3rem;
    }
    .hero p {
        color: #8b95a1;
        font-size: 1rem;
        font-weight: 300;
    }

    .result-card {
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1.2rem 0;
        text-align: center;
    }
    .result-pneumonia {
        background: linear-gradient(135deg, #2d1515 0%, #3d1a1a 100%);
        border: 1px solid #c0392b;
    }
    .result-normal {
        background: linear-gradient(135deg, #0d2318 0%, #0f2d1e 100%);
        border: 1px solid #27ae60;
    }
    .result-label {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 2px;
    }
    .label-pneumonia { color: #e74c3c; }
    .label-normal    { color: #2ecc71; }
    .result-sub {
        font-size: 0.9rem;
        color: #8b95a1;
        margin-top: 0.4rem;
    }

    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-box {
        flex: 1;
        background: #1a1d26;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #2a2d3a;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #8b95a1;
        margin-top: 0.2rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .warning-box {
        background: #1c1a0d;
        border: 1px solid #f39c12;
        border-radius: 8px;
        padding: 0.8rem 1.2rem;
        color: #f39c12;
        font-size: 0.85rem;
        margin-top: 1rem;
    }

    .upload-hint {
        color: #8b95a1;
        font-size: 0.85rem;
        text-align: center;
        margin-top: 0.5rem;
    }

    div[data-testid="stFileUploader"] {
        background: #1a1d26;
        border: 2px dashed #2a2d3a;
        border-radius: 12px;
        padding: 1rem;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #4a90d9;
    }
</style>
""", unsafe_allow_html=True)


# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return load_model("best_model.pth")


# ── Grad-CAM heatmap ──────────────────────────────────────────────────────────
def generate_gradcam(model, tensor):
    """Generate Grad-CAM heatmap for the last conv layer."""
    gradients, activations = [], []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    def forward_hook(module, input, output):
        activations.append(output)

    handle_f = model.block3[0].register_forward_hook(forward_hook)
    handle_b = model.block3[0].register_backward_hook(backward_hook)

    model.eval()
    tensor.requires_grad_(True)
    output = model(tensor)
    model.zero_grad()
    output.backward()

    handle_f.remove()
    handle_b.remove()

    grad  = gradients[0].detach().cpu()
    act   = activations[0].detach().cpu()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam   = (weights * act).sum(dim=1).squeeze()
    cam   = torch.clamp(cam, min=0)
    cam   = cam.numpy()
    cam   = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam   = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay_heatmap(original_img_np, cam):
    """Overlay Grad-CAM heatmap on original grayscale image."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    gray_rgb = cv2.cvtColor(original_img_np, cv2.COLOR_GRAY2RGB)
    overlay  = cv2.addWeighted(gray_rgb, 0.5, heatmap, 0.5, 0)
    return overlay


# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🫁 Pneumonia Detector</h1>
    <p>CNN-based chest X-ray analysis · Upload an image to get a diagnosis</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Detection threshold",
        min_value=0.05, max_value=0.50,
        value=0.10, step=0.01,
        help="Lower = more sensitive (catches more pneumonia, more false alarms). Default 0.1 is tuned for high recall."
    )
    show_gradcam = st.checkbox("Show Grad-CAM heatmap", value=True,
                               help="Highlights the regions the model focused on.")

    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    st.markdown("""
    | Metric | Value |
    |---|---|
    | Sensitivity | 90.4% |
    | Specificity | 81.8% |
    | Threshold | 0.10 |
    """)
    st.markdown("---")
    st.caption("⚠️ For research use only. Not a substitute for clinical diagnosis.")

# Upload
uploaded_file = st.file_uploader(
    "Upload a chest X-ray",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)
st.markdown('<p class="upload-hint">Supports JPG, JPEG, PNG · Chest X-ray images only</p>',
            unsafe_allow_html=True)

# Predict
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.markdown("**Original X-ray**")
        st.image(image, use_container_width=True, clamp=True)

    # Run prediction
    with st.spinner("Analyzing X-ray..."):
        try:
            model  = get_model()
            result = predict(model, image, threshold=threshold)

            # Grad-CAM
            if show_gradcam:
                tensor = preprocess_image(image)
                cam    = generate_gradcam(model, tensor)
                gray   = np.array(image.convert("L").resize((IMG_SIZE, IMG_SIZE)))
                overlay = overlay_heatmap(gray, cam)

                with col2:
                    st.markdown("**Grad-CAM — regions of interest**")
                    st.image(overlay, use_container_width=True, clamp=True)
            else:
                with col2:
                    st.empty()

        except FileNotFoundError:
            st.error("❌ `best_model.pth` not found. Make sure the model weights file is in the same directory as this app.")
            st.stop()

    # Result card
    label    = result["label"]
    is_pneu  = label == "PNEUMONIA"
    card_cls = "result-pneumonia" if is_pneu else "result-normal"
    lbl_cls  = "label-pneumonia"  if is_pneu else "label-normal"
    icon     = "🔴" if is_pneu else "🟢"

    st.markdown(f"""
    <div class="result-card {card_cls}">
        <div class="result-label {lbl_cls}">{icon} {label}</div>
        <div class="result-sub">{"Pneumonia detected — consult a physician." if is_pneu else "No pneumonia detected."}</div>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-value">{result['pneumonia_risk']:.1f}%</div>
            <div class="metric-label">Pneumonia Risk</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{result['normal_prob']:.1f}%</div>
            <div class="metric-label">Normal Probability</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{result['confidence']:.1f}%</div>
            <div class="metric-label">Confidence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Probability bar
    st.markdown("**Risk breakdown**")
    prob_pneu = result['pneumonia_risk'] / 100
    prob_norm = result['normal_prob'] / 100

    fig, ax = plt.subplots(figsize=(6, 0.8))
    fig.patch.set_facecolor('#0f1117')
    ax.set_facecolor('#0f1117')
    ax.barh(0, prob_pneu, color='#e74c3c', height=0.5, label='Pneumonia')
    ax.barh(0, prob_norm, left=prob_pneu, color='#2ecc71', height=0.5, label='Normal')
    ax.axvline(threshold, color='#f39c12', linewidth=1.5, linestyle='--')
    ax.set_xlim(0, 1)
    ax.axis('off')
    ax.legend(loc='upper right', fontsize=7, framealpha=0,
              labelcolor='white', ncol=2)
    plt.tight_layout(pad=0)
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown(f"""
    <div class="warning-box">
        ⚠️ <strong>Clinical disclaimer:</strong> This tool is for research and educational purposes only.
        A positive result does not confirm pneumonia. Always consult a licensed radiologist or physician
        for medical diagnosis and treatment decisions.
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center; padding: 3rem 0; color: #4a5568;">
        <div style="font-size: 3rem;">🩻</div>
        <div style="margin-top: 0.5rem; font-size: 0.95rem;">Upload a chest X-ray to begin analysis</div>
    </div>
    """, unsafe_allow_html=True)