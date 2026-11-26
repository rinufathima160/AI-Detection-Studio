import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
import tensorflow as tf
from keras.src.legacy.saving import legacy_h5_format
from keras.models import load_model
# Project folder path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@st.cache_resource
def load_age_gender_model():

    model_path = os.path.join(BASE_DIR, "Age_Sex_Detection.h5")

    try:
        model = legacy_h5_format.load_model_from_hdf5(
            model_path,
            custom_objects={"mae": "mae"}
        )
        return model

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
# Load Haar Cascade face detector
CASCADE_PATH = os.path.join(
    BASE_DIR,
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)


def detect_faces(image):

    image_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(60, 60)
    )

    return faces
# Preprocess image for model
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((48, 48))

    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# Preprocess individual face
def preprocess_face(image, x, y, w, h):
    image_array = np.array(image.convert("RGB"))

    face = image_array[y:y+h, x:x+w]
    face_image = Image.fromarray(face)

    return preprocess_image(face_image)


# Predict age and gender
def predict_age_gender(model, image_array):

    predictions = model.predict(image_array)

    predicted_age = int(np.round(predictions[1][0][0]))

    gender_prob = float(predictions[0][0][0])

    predicted_gender = "Female" if gender_prob > 0.5 else "Male"

    gender_confidence = (
        gender_prob if predicted_gender == "Female"
        else 1 - gender_prob
    )

    return predicted_age, predicted_gender, float(gender_confidence)
def show_age_gender():

    st.title("Age & Gender Detection")
    st.write("Upload an image to detect faces and predict their age and gender.")

    # Load model
    with st.spinner("Loading model..."):
        model = load_age_gender_model()

    if model is None:
        st.error("Unable to load the age and gender model.")
        return

    # Image uploader
    uploaded_files = st.file_uploader(
        "Upload images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="age_gender_uploader"
    )

    if st.button("Detect Age & Gender", key="age_gender_detect"):

        if uploaded_files:

            for i, uploaded_file in enumerate(uploaded_files):

                st.subheader(f"Image {i + 1}")

                image = Image.open(uploaded_file).convert("RGB")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        image,
                        caption=uploaded_file.name,
                        use_column_width=True
                    )

                faces = detect_faces(image)
                image_array = np.array(image)

                if len(faces) == 0:
                    st.warning("No faces detected in this image.")

                for index, (x, y, w, h) in enumerate(faces):

                    face_input = preprocess_face(image, x, y, w, h)

                    age, gender, confidence = predict_age_gender(
                        model, face_input
                    )

                    cv2.rectangle(
                        image_array,
                        (x, y),
                        (x + w, y + h),
                        (255, 0, 0),
                        3
                    )

                    label = f"{gender}, Age: {age}"

                    cv2.putText(
                        image_array,
                        label,
                        (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    st.write(
                        f"**Face {index + 1}:** "
                        f"Age: {age} | Gender: {gender}"
                    )

                with col2:
                    st.image(
                        image_array,
                        caption="Detection Result",
                        use_column_width=True
                    )

        else:
            st.info("Please upload at least one image.")