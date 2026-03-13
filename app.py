import streamlit as st
import cv2
import numpy as np

from video_emotion import predict_video_emotion
from audio_emotion import predict_audio_emotion
from fusion import fuse_emotions
from text_emotion import predict_text_emotion
from agent import generate_agent_plan


# ==============================
# DISPLAY AGENT OUTPUT
# ==============================

def display_agent_output(agent_plan):

    st.markdown("### 🤖 Agent Decision")
    st.write(f"Intervention Type: {agent_plan.get('intervention_type', 'N/A')}")
    st.write(f"Reason: {agent_plan.get('reason', 'N/A')}")

    st.markdown("### 💬 Agent Response")
    st.info(agent_plan.get("message", ""))

    youtube_query = agent_plan.get("youtube_query", "")

    if youtube_query:
        # Proper YouTube embed format (no blocking issue)
        youtube_embed_url = (
            "https://www.youtube.com/embed?listType=search&list="
            + youtube_query.replace(" ", "+")
        )

        st.markdown("### 🎵 Recommended Music")
        st.components.v1.iframe(youtube_embed_url, height=400)

        # Optional clickable link
        youtube_search_url = (
            "https://www.youtube.com/results?search_query="
            + youtube_query.replace(" ", "+")
        )

        st.link_button("🎧 Open in YouTube", youtube_search_url)


# ==============================
# MAIN APP
# ==============================

st.set_page_config(page_title="Multimodal Emotion Agent", layout="wide")

st.title("🎭 Multimodal Emotion Detection System (Agentic AI Powered)")

mode = st.sidebar.selectbox(
    "Choose Mode",
    ["Text", "Audio", "Video", "Multimodal (Audio + Video)"]
)


# ---------------- TEXT MODE ----------------

if mode == "Text":

    text = st.text_area("Enter your feelings")

    if st.button("Analyze Text"):

        if not text:
            st.warning("Please enter text first.")
        else:
            emotion = predict_text_emotion(text)
            agent_plan = generate_agent_plan(emotion)

            st.success(f"Detected Emotion: {emotion}")
            display_agent_output(agent_plan)


# ---------------- AUDIO MODE ----------------

elif mode == "Audio":

    audio_file = st.audio_input("🎤 Record Your Voice")

    if st.button("Analyze Audio"):

        if audio_file is None:
            st.warning("Please record audio first.")
        else:
            with open("temp_audio.wav", "wb") as f:
                f.write(audio_file.read())

            emotion = predict_audio_emotion("temp_audio.wav")
            agent_plan = generate_agent_plan(emotion)

            st.success(f"Detected Emotion: {emotion}")
            display_agent_output(agent_plan)


# ---------------- VIDEO MODE ----------------

elif mode == "Video":

    image = st.camera_input("📷 Capture Facial Expression")

    if st.button("Analyze Video"):

        if image is None:
            st.warning("Please capture image first.")
        else:
            file_bytes = np.asarray(bytearray(image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)

            emotion = predict_video_emotion(frame)
            agent_plan = generate_agent_plan(emotion)

            st.success(f"Detected Emotion: {emotion}")
            display_agent_output(agent_plan)


# ---------------- MULTIMODAL MODE ----------------

elif mode == "Multimodal (Audio + Video)":

    st.write("Capture both face and voice.")

    image = st.camera_input("📷 Capture Facial Expression")
    audio_file = st.audio_input("🎤 Record Your Voice")

    if st.button("Analyze Multimodal Emotion"):

        if image is None or audio_file is None:
            st.warning("Please capture both image and audio.")
        else:
            file_bytes = np.asarray(bytearray(image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, 1)

            with open("temp_audio.wav", "wb") as f:
                f.write(audio_file.read())

            video_emotion = predict_video_emotion(frame)
            audio_emotion = predict_audio_emotion("temp_audio.wav")

            final_emotion = fuse_emotions(video_emotion, audio_emotion)
            agent_plan = generate_agent_plan(final_emotion)

            st.success(f"Facial Emotion: {video_emotion}")
            st.success(f"Vocal Emotion: {audio_emotion}")
            st.success(f"Final Emotion: {final_emotion}")

            display_agent_output(agent_plan)