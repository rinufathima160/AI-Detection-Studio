
import streamlit as st
import cv2
import numpy as np
import csv
import os
import tempfile
import av
import pandas as pd

from datetime import datetime
from collections import Counter
from threading import Lock
from PIL import Image

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase
)

from age_gender import (
    load_age_gender_model,
    detect_faces,
    preprocess_face,
    predict_age_gender
)


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LOG_FILE = os.path.join(
    BASE_DIR,
    "senior_citizen_visits.csv"
)

CSV_LOCK = Lock()


# --------------------------------------------------
# CSV LOGGING
# --------------------------------------------------

def log_visit(age, gender):

    file_exists = os.path.isfile(LOG_FILE)

    with CSV_LOCK:

        with open(LOG_FILE, mode="a", newline="") as file:

            writer = csv.writer(file)

            if not file_exists:
                writer.writerow([
                    "Age",
                    "Gender",
                    "Status",
                    "Visit Time"
                ])

            status = (
                "Senior Citizen"
                if age > 60
                else "Not Senior"
            )

            visit_time = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            writer.writerow([
                age,
                gender,
                status,
                visit_time
            ])


# --------------------------------------------------
# DISPLAY CSV RECORDS ON WEBSITE
# --------------------------------------------------

def show_visit_records():

    st.subheader("Visit Records")

    if st.button("Refresh Visit Records"):
        st.rerun()

    if not os.path.exists(LOG_FILE):

        st.info(
            "No visit records available yet. "
            "Start webcam detection or process a video."
        )

        return

    try:

        with CSV_LOCK:
            df = pd.read_csv(LOG_FILE)

        if df.empty:

            st.info("No visit records available yet.")
            return

        # Statistics
        total_visits = len(df)

        senior_count = len(
            df[df["Status"] == "Senior Citizen"]
        )

        non_senior_count = len(
            df[df["Status"] == "Not Senior"]
        )

        # Display metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Visits",
            total_visits
        )

        col2.metric(
            "Senior Citizens",
            senior_count
        )

        col3.metric(
            "Non-Senior",
            non_senior_count
        )

        st.divider()

        # Display records
        st.write("**All Visit Records**")

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

        # Download CSV
        with open(LOG_FILE, "rb") as file:

            st.download_button(
                label="Download CSV Records",
                data=file,
                file_name="senior_citizen_visits.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Unable to display visit records: {e}"
        )


# --------------------------------------------------
# LIVE WEBCAM PROCESSOR
# --------------------------------------------------

class SeniorCitizenProcessor(VideoProcessorBase):

    def __init__(self, model):

        self.model = model
        self.frame_count = 0
        self.tracked_faces = []

    def recv(self, frame):

        self.frame_count += 1

        image = frame.to_ndarray(
            format="bgr24"
        )

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(
            rgb_image
        )

        faces = detect_faces(pil_image)

        # Remove expired tracks
        self.tracked_faces = [
            track for track in self.tracked_faces
            if self.frame_count - track["last_seen"] < 90
        ]

        for (x, y, w, h) in faces:

            face_input = preprocess_face(
                pil_image,
                x, y, w, h
            )

            age, gender, confidence = predict_age_gender(
                self.model,
                face_input
            )

            status = (
                "Senior Citizen"
                if age > 60
                else "Not Senior"
            )

            center = (
                x + w // 2,
                y + h // 2
            )

            matched = False

            for track in self.tracked_faces:

                old_center = track["center"]

                distance = (
                    (center[0] - old_center[0]) ** 2
                    + (center[1] - old_center[1]) ** 2
                ) ** 0.5

                if distance < 100:

                    track["center"] = center
                    track["last_seen"] = self.frame_count

                    matched = True
                    break

            if not matched:

                self.tracked_faces.append({
                    "center": center,
                    "last_seen": self.frame_count
                })

                log_visit(age, gender)

            color = (
                (0, 0, 255)
                if age > 60
                else (0, 255, 0)
            )

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"{gender}, Age: {age}, {status}"

            cv2.putText(
                image,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# --------------------------------------------------
# UPLOADED VIDEO PROCESSING
# --------------------------------------------------

def process_uploaded_video(video_path, model):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        st.error(
            "Unable to open the uploaded video."
        )

        return

    stframe = st.empty()

    frame_count = 0
    tracks = []

    # Process every 15th frame
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % 15 != 0:
            continue

        rgb_image = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(
            rgb_image
        )

        faces = detect_faces(pil_image)

        # Remove old tracks
        tracks = [
            track for track in tracks
            if frame_count - track["last_seen"] <= 45
        ]

        matched_tracks = set()

        for (x, y, w, h) in faces:

            face_input = preprocess_face(
                pil_image,
                x, y, w, h
            )

            age, gender, confidence = predict_age_gender(
                model,
                face_input
            )

            center = (
                x + w // 2,
                y + h // 2
            )

            best_track = None
            best_distance = 250

            # Find nearest unmatched track
            for index, track in enumerate(tracks):

                if index in matched_tracks:
                    continue

                old_center = track["center"]

                distance = (
                    (center[0] - old_center[0]) ** 2
                    + (center[1] - old_center[1]) ** 2
                ) ** 0.5

                if distance < best_distance:

                    best_distance = distance
                    best_track = index

            if best_track is None:

                tracks.append({
                    "center": center,
                    "ages": [age],
                    "genders": [gender],
                    "last_seen": frame_count
                })

                matched_tracks.add(
                    len(tracks) - 1
                )

            else:

                track = tracks[best_track]

                track["center"] = center
                track["ages"].append(age)
                track["genders"].append(gender)
                track["last_seen"] = frame_count

                matched_tracks.add(best_track)

            status = (
                "Senior Citizen"
                if age > 60
                else "Not Senior"
            )

            color = (
                (0, 0, 255)
                if age > 60
                else (0, 255, 0)
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            label = f"{gender}, Age: {age}, {status}"

            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        stframe.image(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            ),
            channels="RGB",
            width="stretch"
        )

    cap.release()

    # Save one result per tracked face
    for track in tracks:

        final_age = int(
            np.median(track["ages"])
        )

        final_gender = Counter(
            track["genders"]
        ).most_common(1)[0][0]

        log_visit(
            final_age,
            final_gender
        )

    st.success(
        "Video processing completed."
    )

    st.info(
        f"CSV file location: {LOG_FILE}"
    )

    st.write(
        f"Face tracks recorded: {len(tracks)}"
    )


# --------------------------------------------------
# MAIN SENIOR CITIZEN INTERFACE
# --------------------------------------------------

def show_senior_citizen():

    st.title("Senior Citizen Detection")

    st.write(
        "Detect multiple people using your webcam "
        "or an uploaded video and estimate their "
        "age and gender."
    )

    # Load existing model
    model = load_age_gender_model()

    if model is None:

        st.error(
            "Age and gender model could not be loaded."
        )

        return

    # ----------------------------------------------
    # LIVE WEBCAM
    # ----------------------------------------------

    st.subheader("Live Webcam Detection")

    webrtc_streamer(
        key="senior-citizen-webcam",
        video_processor_factory=lambda:
            SeniorCitizenProcessor(model),
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.info(
        "People estimated to be above 60 are "
        "marked as Senior Citizens."
    )

    # ----------------------------------------------
    # VIDEO UPLOAD
    # ----------------------------------------------

    st.divider()

    st.subheader("Upload a Video")

    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        key="senior_video_upload"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("Process Video"):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_video:

                temp_video.write(
                    uploaded_video.getvalue()
                )

                video_path = temp_video.name

            try:

                process_uploaded_video(
                    video_path,
                    model
                )

            finally:

                if os.path.exists(video_path):
                    os.remove(video_path)

    # ----------------------------------------------
    # VISIT RECORDS
    # ----------------------------------------------

    st.divider()

    st.header("Senior Citizen Visit Records")

    show_visit_records()
