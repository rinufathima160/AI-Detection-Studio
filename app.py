import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
import tensorflow as tf
from keras.src.legacy.saving import legacy_h5_format
from keras.models import load_model

# Set page configuration
st.set_page_config(
    page_title="Age & Gender Detector",
    page_icon="👤",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS for styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2563EB;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .result-text {
        font-size: 1.5rem;
        font-weight: 500;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .image-container {
        margin-bottom: 2rem;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: rgba(237, 242, 247, 0.5);
    }
    
    .app-footer {
        text-align: center;
        margin-top: 2rem;
        opacity: 0.7;
    }
    
    .stButton>button {
        background-color: #2563EB;
        color: white;
        font-weight: bold;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        border: none;
    }
    
    .stButton>button:hover {
        background-color: #1E40AF;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Function to load the model (with caching for performance)
@st.cache_resource
def load_age_gender_model():
    try:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(BASE_DIR, "Age_Sex_Detection.h5")
        model = legacy_h5_format.load_model_from_hdf5(
            model_path, custom_objects={"mae": "mae"}
        )
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load Haar Cascade face detector
CASCADE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "haarcascade_frontalface_default.xml"
)
face_detector = cv2.CascadeClassifier(CASCADE_PATH)

if face_detector.empty():
    st.error("Error loading face detection model.")
# Function to detect multiple faces

# Function to detect multiple faces
def detect_faces(image):
    image_array = np.array(image.convert("RGB"))

    gray_image = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(60, 60)
    )

    # Filter small false detections
    min_face_size = int(min(gray_image.shape) * 0.06)

    filtered_faces = []

    for (x, y, w, h) in faces:
        if w >= min_face_size and h >= min_face_size:
            filtered_faces.append((x, y, w, h))

    return remove_duplicate_faces(filtered_faces)


# Remove duplicate overlapping face detections
def remove_duplicate_faces(faces):
    faces = sorted(faces, key=lambda face: face[2] * face[3])

    filtered_faces = []

    for face in faces:
        x1, y1, w1, h1 = face
        duplicate = False

        for kept_face in filtered_faces:
            x2, y2, w2, h2 = kept_face

            overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))

            intersection = overlap_x * overlap_y
            smaller_area = min(w1 * h1, w2 * h2)

            if smaller_area > 0 and intersection / smaller_area > 0.3:
                duplicate = True
                break

        if not duplicate:
            filtered_faces.append(face)

    return np.array(filtered_faces)

    
# Function to preprocess the image
def preprocess_image(uploaded_image):
    # Convert to RGB if needed
    if uploaded_image.mode != "RGB":
        uploaded_image = uploaded_image.convert("RGB")

    # Resize to 48x48
    image = uploaded_image.resize((48, 48))

    # Convert to numpy array and normalize
    image_array = np.array(image) / 255.0

    # Expand dimensions for model input
    return np.expand_dims(image_array, axis=0)

# Function to preprocess an individual face
def preprocess_face(image, x, y, w, h):
    image_array = np.array(image.convert("RGB"))

    # Crop the detected face
    face = image_array[y:y+h, x:x+w]

    # Convert cropped face into PIL image
    face_image = Image.fromarray(face)

    # Resize and normalize using existing preprocessing
    return preprocess_image(face_image)

# Function to make prediction

def predict_age_gender(model, image_array):
    try:
        predictions = model.predict(image_array)
        print("Raw model predictions:", predictions)
        # Get age prediction (assuming age is second output)
        predicted_age = int(np.round(predictions[1][0][0]))
        gender_prob = float(predictions[0][0][0])
        predicted_gender = "Female" if gender_prob > 0.5 else "Male"
        gender_confidence = (
            gender_prob if predicted_gender == "Female" else 1 - gender_prob
        )

        return predicted_age, predicted_gender, float(gender_confidence)
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None, None, None


# Helper function to convert hex color to RGB
def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


# Main function
def main():
    # Header
    st.markdown(
        '<div class="main-header">Age and Gender Detector</div>', unsafe_allow_html=True
    )

    # Load model
    with st.spinner("Loading model... This may take a moment."):
        model = load_age_gender_model()

    if model is None:
        st.warning("Please make sure the model file exists at the specified path.")
        return

    # File uploader - Allow multiple files
    st.markdown('<div class="sub-header">Upload Images</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Choose one or more images...",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )


# Process button
    if st.button("Detect Age & Gender", key="detect_age_gender"):

        if uploaded_files:
            with st.spinner("Analyzing images..."):
                # Process each image
                for i, uploaded_file in enumerate(uploaded_files):
                    with st.container():
                        st.markdown(
                            '<div class="image-container">',
                            unsafe_allow_html=True
                        )

                        st.markdown(
                            f"<h3>Image {i+1}</h3>",
                            unsafe_allow_html=True
                        )

                        col1, col2 = st.columns([1, 1])

                        image = Image.open(uploaded_file)
                        col1.image(
                            image,
                            caption=f"Image {i+1}: {uploaded_file.name}",
                            use_column_width=True,
                        )
                        faces = detect_faces(image)
                        
                        face_results = []

                        for index, (x, y, w, h) in enumerate(faces):
                            face_input = preprocess_face(image, x, y, w, h)

                            age, gender, confidence = predict_age_gender(model, face_input)

                            face_results.append({
                                "face": index + 1,
                                "age": age,
                                "gender": gender,
                                "confidence": confidence,
                                "coordinates": (x, y, w, h)
                            })
                        print("Number of faces detected:", len(faces))
                        print("Face coordinates:", faces)
                        image_array = np.array(image.convert("RGB"))

                        for result in face_results:
                            x, y, w, h = result["coordinates"]
                            age = result["age"]
                            gender = result["gender"]


                            # Draw rectangle around the face
                            cv2.rectangle(
                                image_array,
                                (x, y),
                                (x + w, y + h),
                                (255, 0, 0),
                                5
                            )

                            # Display age, gender and senior status
                            label = f"{gender}, Age: {age}"

                            cv2.putText(
                                image_array,
                                label,
                                (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 0),
                                2
                            )

                        st.image(image_array, caption="Age and Gender Detection", use_column_width=True)

                        st.markdown("</div>", unsafe_allow_html=True)

                        if i < len(uploaded_files) - 1:
                            st.markdown("<hr>", unsafe_allow_html=True)

        else:
            st.info("Please upload one or more images first.")


    # Footer
    st.markdown(
        '<div class="app-footer">Powered by NULLCLASS🧑‍💻</div>', unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
