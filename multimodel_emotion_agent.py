import cv2
import numpy as np
import time
import sounddevice as sd
import wavio
import webbrowser
import pyttsx3
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from groq import Groq

# ------------------------------------------------------
# CONFIG
# ------------------------------------------------------
GROQ_API_KEY = "GROQ_API_KEY"
AUDIO_RATE = 44100
AUDIO_DURATION = 5

groq_client = Groq(api_key=GROQ_API_KEY)

model = load_model("fer2013_emotion_model.h5")
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


# ------------------------------------------------------
# STEP 1 — VIDEO EMOTION
# ------------------------------------------------------
def detect_video_emotion():
    print("🎥 Press 'r' to record 10 seconds")

    cap = cv2.VideoCapture(0)
    frames = []
    started = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Press r to start", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            print("🎬 Recording...")
            started = True
            start = time.time()

        if started:
            frames.append(frame)
            if time.time() - start >= 10:
                print("📹 Video recorded.")
                break

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    scores = {e: 0 for e in emotion_labels}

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
                scores[e] += preds[i]

    total = sum(scores.values()) or 1
    final = {e: round(scores[e] / total, 3) for e in emotion_labels}

    print("🎭 Video emotion:", final)
    return final


# ------------------------------------------------------
# STEP 2 — AUDIO EMOTION (WHISPER + GROQ)
# ------------------------------------------------------
def detect_audio_emotion():

    print("🎤 Recording audio for 5 seconds...")

    audio = sd.rec(int(AUDIO_DURATION * AUDIO_RATE), samplerate=AUDIO_RATE, channels=1, dtype='float32')
    sd.wait()
    wavio.write("audio.wav", audio, AUDIO_RATE, sampwidth=2)

    print("🧠 Transcribing using Whisper on Groq...")

    with open("audio.wav", "rb") as f:
        transcript = groq_client.audio.transcriptions.create(
            file=("audio.wav", f.read()),
            model="whisper-large-v3"
        )

    text = transcript.text.lower()
    print("📝 Transcript:", text)

    emotions = {
        "Happy": 0, "Sad": 0, "Angry": 0, "Neutral": 0,
        "Disgust": 0, "Fear": 0, "Surprise": 0
    }

    if any(w in text for w in ["sad", "tired", "down"]):
        emotions["Sad"] = 1
    elif any(w in text for w in ["happy", "good", "great"]):
        emotions["Happy"] = 1
    elif any(w in text for w in ["angry", "annoyed"]):
        emotions["Angry"] = 1
    else:
        emotions["Neutral"] = 1

    return emotions, text


# ------------------------------------------------------
# STEP 3 — FUSION
# ------------------------------------------------------
def fuse(video_scores, audio_scores, vw=0.6, aw=0.4):
    fused = {}
    for e in emotion_labels:
        fused[e] = video_scores[e] * vw + audio_scores.get(e, 0) * aw

    dominant = max(fused, key=fused.get)
    print("\n🧩 Fused Emotion:", dominant)
    return dominant


# ------------------------------------------------------
# STEP 4 — AGENTIC AI USING GROQ
# ------------------------------------------------------
def groq_agent(emotion, transcript):

    prompt = f"""
    You are an empathetic wellbeing AI.
    Detected emotion: {emotion}
    User said: "{transcript}"

    Return JSON:
    {{
      "response_message": "...",
      "emotion_reason": "...",
      "song_query": "...",
      "quote": "...",
      "exercise": "..."
    }}
    """

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    content = response.choices[0].message.content
    json_text = content[content.find("{"):content.rfind("}")+1]
    return json.loads(json_text)


# ------------------------------------------------------
# STEP 5 — RESPONSE OUTPUT
# ------------------------------------------------------
def speak(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def show_result(result):
    print("\n💬 Message:", result["response_message"])
    print("🧠 Reason:", result["emotion_reason"])
    print("💡 Quote:", result["quote"])
    print("🧘 Exercise:", result["exercise"])

    youtube = f"https://www.youtube.com/results?search_query={result['song_query'].replace(' ','+')}"
    print("🎵 Song:", youtube)

    webbrowser.open(youtube)
    speak(result["response_message"])


# ------------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------------
def run():
    print("🚀 Starting full system...\n")

    video_scores = detect_video_emotion()
    audio_scores, text = detect_audio_emotion()
    fused = fuse(video_scores, audio_scores)
    result = groq_agent(fused, text)

    show_result(result)


if __name__ == "__main__":
    run()
