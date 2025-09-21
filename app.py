import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import json
import os

# ===== Load model and class indices =====
MODEL_PATH = os.path.join("models", "plant_disease_cnn.h5")
CLASS_PATH = os.path.join("models", "class_indices.json")

model = load_model(MODEL_PATH)
with open(CLASS_PATH, "r") as f:
    class_indices = json.load(f)

idx_to_class = {v:k for k,v in class_indices.items()}
IMG_SIZE = 128

st.title("🌿 Plant Disease Detection")
st.write("Upload a leaf image and get the predicted disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_array = np.array(image.resize((IMG_SIZE, IMG_SIZE)))/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    pred_idx = np.argmax(predictions)
    label = idx_to_class[pred_idx]

    st.success(f"Prediction: {label}")
