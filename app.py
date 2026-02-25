import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

st.title("Multilingual Handwritten Character Recognition")

# Language selector
language = st.selectbox("Select Language", ["sinhala", "hindi"])

# Load model
model = load_model(f"models/model_{language}.h5")

st.write("Draw a character below:")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=10,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    img = canvas_result.image_data

    # Convert to grayscale
    img = cv2.cvtColor(img.astype('uint8'), cv2.COLOR_BGR2GRAY)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28))
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Class: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")