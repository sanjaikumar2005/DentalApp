import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms

import os
import streamlit as st
import torch
import gdown

# ===== GOOGLE DRIVE MODEL =====
FILE_ID = "1jFsvVVLK_VBtGiRcHj-Hv0cBOs-FjBCu"
MODEL_URL = f"https://drive.google.com/uc?id={FILE_ID}"
MODEL_PATH = "model.pt"

# ===== DOWNLOAD MODEL IF NOT EXISTS =====
if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading model... Please wait ⏳"):
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

# ===== LOAD MODEL =====
@st.cache_resource
def load_model(path):
    return torch.jit.load(path, map_location="cpu")

model = load_model(MODEL_PATH)

st.success("Model loaded successfully ✅")


# ---------------- CONFIG ----------------
st.set_page_config(page_title="Dental Health App", layout="centered")

CLASSES = ["Calculus", "Gingivitis"]
MODEL_PATH = "model.pt"
CONF_THRESHOLD = 0.60  # <60% → Healthy

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    return model

model = load_model()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------- UI ----------------
st.title("🦷 Dental Disease Detection")
st.write("Upload image or use camera")

option = st.radio("Choose input method:", ["Upload Image", "Use Camera"])

image = None
if option == "Upload Image":
    file = st.file_uploader("Upload dental image", type=["jpg", "png", "jpeg"])
    if file:
        image = Image.open(file)

else:
    cam = st.camera_input("Capture dental image")
    if cam:
        image = Image.open(cam)

if image:
    st.image(image, caption="Input Image", use_column_width=True)

    if st.button("🔍 Predict"):
        img = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = torch.softmax(model(img), dim=1)
            conf, pred = torch.max(output, 1)

        confidence = conf.item()
        label = CLASSES[pred.item()]

        if confidence < CONF_THRESHOLD:
            st.success("✅ Healthy")
            st.write("🟢 No dental disease detected.")
        else:
            st.error(f"⚠️ Detected: {label}")
            st.write(f"Confidence: {confidence*100:.2f}%")

            if label == "Calculus":
                st.info("""
                🩺 **Suggestions**
                - Professional dental cleaning
                - Brush twice daily
                - Use anti-tartar toothpaste
                """)
            else:
                st.info("""
                🩺 **Suggestions**
                - Improve oral hygiene
                - Use antiseptic mouthwash
                - Consult dentist if bleeding persists
                """)

st.divider()
st.subheader("💬 Ask a Question")

user_text = st.text_input("Type your concern:")
if user_text:
    if "pain" in user_text.lower():
        st.write("🔴 Please consult a dentist immediately.")
    elif "bleeding" in user_text.lower():
        st.write("🟠 Gingivitis symptoms detected.")
    else:
        st.write("🟢 Maintain good oral hygiene.")
