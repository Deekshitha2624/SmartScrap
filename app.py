import json
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

import tensorflow as tf
from keras.models import load_model


st.set_page_config(page_title="Smart Scrap", page_icon="♻️")

st.title(" ♻️SMART SCRAP")
st.caption("AI POWERED WASTE CLASSIFIER AS PLASTIC, METAL OR GLASS")

MODEL_PATH = Path("smart_scrap_model.h5")
CLASS_NAMES_PATH = Path("class_names.json")
DISPOSAL_PATH = Path("disposal_tips.json")
IMPACT_PATH = Path("impact_messages.json")

# Check for missing files
missing = [p.name for p in [MODEL_PATH, CLASS_NAMES_PATH, DISPOSAL_PATH, IMPACT_PATH] if not p.exists()]
if missing:
    st.warning("Missing files: " + ", ".join(missing))
    st.info("Run training first:  python train_model.py")
    st.stop()

# Load model and JSON files
model = load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    idx_to_class = json.load(f)  # e.g., {"0": "glass", "1": "metal", "2": "plastic"}

with open("disposal_tips.json", encoding="utf-8") as f:
    DISPOSAL_TIPS = json.load(f)


   

with open(IMPACT_PATH, "r") as f:
    IMPACT_MESSAGES = json.load(f)  # Updated impact messages JSON

# Prepare class names list
num_classes = len(idx_to_class)
class_names = [idx_to_class[str(i)] for i in range(num_classes)]

# File uploader
uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

# Preprocessing function
def preprocess(img: Image.Image, size=(224,224)):
    img = img.convert("RGB").resize(size)
    arr = np.array(img) / 255.0
    x = np.expand_dims(arr, axis=0).astype("float32")
    return x

# Prediction and display
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Input", use_container_width=True)


    x = preprocess(img, size=(224,224))
    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    label = class_names[idx]

    st.subheader(f"Prediction: **{label}** ({conf*100:.1f}%)")

    
    # Country selector
    # Country selector
    country = st.selectbox("🌍 Select your country", list(DISPOSAL_TIPS.keys()))

    # Show segregation rule based on country
    st.markdown("### 🗑️ Smart Disposal Advisor")
    rule = DISPOSAL_TIPS.get(country, {}).get(label, "Follow local rules.")
    st.info(f"In **{country}**, dispose {label.capitalize()} in: {rule}")

    st.markdown("### 🌍 Recycling Impact Simulation")
    st.write(IMPACT_MESSAGES.get(label, "Recycling reduces waste and conserves resources."))

    if conf < 0.6:
        st.info("Low confidence. Try a clearer photo or another angle.")
