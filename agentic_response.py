import cv2
import numpy as np
import time
import sounddevice as sd
import wavio
import requests
import json
import webbrowser
import pyttsx3
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from groq import Groq

# ------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------
ASSEMBLYAI_API_KEY = "YOUR_ASSEMBLYAI_API_KEY"
GROQ_API_KEY = "YOUR_GROQ_API_KEY"

AUDIO_DURATION = 5
AUDIO_RATE = 44100

# Groq client
groq_client = Groq(api_key=GROQ_API_KEY)

# Load face emotion model
model = load_model("fer2013_emotion_model.h5")
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


# ------------------------------------------------------
# STEP 1 — CAPTURE VIDEO & DETECT FACIAL EMOTION
# ------------------------------------------------------
def detect_video_emotion():
    print("🎥 Starting 10-second video capture... Press 'r' to start")

    cap = cv2.VideoCapture(0)
    frames = []
    started = False
    start_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Video Feed - Press 'r' to record", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r') and not started:
            print("🎬 Recording video...")
            started = True
            start_time = time.time()

        if started:
            frames.append(frame)
            if time.time() - start_time >= 10:
                print("📹 Video recording complete.")
                break

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Analyze every frame for emotion
    emotion_scores = {e: 0 for e in emotion_labels}

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            preds = model.predict(roi)[0]
            for i, e in enumerate(emotion_labels):
                emotion_scores[e] += preds[i]

    total = sum(emotion_scores.values()) or 1
    video_scores = {e: round(v / total, 3) for e, v in emotion_scores.items()}

    print("🎭 Video emotion detected:", video_scores)
    return video_scores


# ------------------------------------------------------
# STEP 2 — CAPTURE AUDIO & ANALYZE SENTIMENT
# ------------------------------------------------------
def detect_audio_emotion():
    print("🎤 Recording audio for 5 seconds...")

    audio = sd.rec(int(AUDIO_DURATION * AUDIO_RATE), samplerate=AUDIO_RATE, channels=1)
    sd.wait()
    wavio.write("audio.wav", audio, AUDIO_RATE, sampwidth=2)

    print("⬆️ Uploading audio to AssemblyAI...")
    headers = {"authorization": ASSEMBLYAI_API_KEY}

    with open("audio.wav", "rb") as f:
        upload = requests.post("https://api.assemblyai.com/v2/upload", headers=headers, data=f)
    audio_url = upload.json()["upload_url"]

    request_data = {
        "audio_url": audio_url,
        "sentiment_analysis": True
    }

    print("🧠 Processing audio...")
    trans = requests.post("https://api.assemblyai.com/v2/transcript",
                          json=request_data, headers=headers)
    trans_id = trans.json()["id"]

    while True:
        poll = requests.get(f"https://api.assemblyai.com/v2/transcript/{trans_id}", headers=headers).json()
        if poll["status"] == "completed":
            break
        time.sleep(2)

    sentiments = poll.get("sentiment_analysis_results", [])

    audio_scores = {"Happy": 0, "Neutral": 0, "Sad": 0,
                    "Angry": 0, "Disgust": 0, "Fear": 0, "Surprise": 0}

    for s in sentiments:
        senti = s["sentiment"].lower()
        if senti == "positive":
            audio_scores["Happy"] += 1
        elif senti == "neutral":
            audio_scores["Neutral"] += 1
        elif senti == "negative":
            audio_scores["Sad"] += 1

    total = sum(audio_scores.values()) or 1
    audio_scores = {e: round(v / total, 3) for e, v in audio_scores.items()}

    print("🎧 Audio emotion detected:", audio_scores)

    transcript = poll.get("text", "")
    return audio_scores, transcript


# ------------------------------------------------------
# STEP 3 — FUSION LOGIC
# ------------------------------------------------------
def fuse_emotions(video_scores, audio_scores, vw=0.6, aw=0.4):
    fused = {}
    for e in emotion_labels:
        fused[e] = video_scores[e] * vw + audio_scores[e] * aw

    total = sum(fused.values()) or 1
    fused = {e: round(f / total, 3) for e, f in fused.items()}

    dominant = max(fused, key=fused.get)
    print("\n🧩 Fused Emotion:", dominant)
    return dominant


# ------------------------------------------------------
# STEP 4 — GROQ AGENTIC AI FOR RECOMMENDATION
# ------------------------------------------------------
def groq_agent(emotion, transcript):
    prompt = f"""
    You are an empathetic wellbeing AI assistant.
    Detected emotion: {emotion}
    User said: "{transcript}"

    Provide a JSON with:
    - emotion_reason
    - response_message
    - song_query
    - quote
    - exercise
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    content = response.choices[0].message.content.strip()
    start = content.find("{")
    end = content.rfind("}") + 1
    return json.loads(content[start:end])


# ------------------------------------------------------
# STEP 5 — TTS + SONG + OUTPUT
# ------------------------------------------------------
def speak(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(text)
    engine.runAndWait()


def show_agent_response(result):
    print("\n🧠 AGENTIC AI RESPONSE")
    print("--------------------------")
    print("💬 Message:", result["response_message"])
    print("📝 Reason:", result["emotion_reason"])
    print("💡 Quote:", result["quote"])
    print("🧘 Exercise:", result["exercise"])

    youtube_url = f"https://www.youtube.com/results?search_query={result['song_query'].replace(' ','+')}"
    print("🎵 YouTube:", youtube_url)

    # Open music
    webbrowser.open(youtube_url)

    # Speak message
    speak(result["response_message"])


# ------------------------------------------------------
# MASTER PIPELINE
# ------------------------------------------------------
def run_multimodal_agent():
    print("🚀 Starting Multimodal Emotion + Agentic AI System\n")

    video_scores = detect_video_emotion()
    audio_scores, transcript = detect_audio_emotion()

    fused_emotion = fuse_emotions(video_scores, audio_scores)

    result = groq_agent(fused_emotion, transcript)

    show_agent_response(result)


if __name__ == "__main__":
    run_multimodal_agent()
