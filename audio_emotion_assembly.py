import sounddevice as sd
import numpy as np
import wavio
from groq import Groq

GROQ_API_KEY = "GROQ_API_KEY"

def detect_audio_emotion():

    client = Groq(api_key=GROQ_API_KEY)

    print("🎤 Recording audio for 5 seconds...")
    duration = 5
    sr = 44100

    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()

    wavio.write("audio.wav", audio, sr, sampwidth=2)

    print("🧠 Transcribing using Whisper on Groq...")

    with open("audio.wav", "rb") as f:
        transcript = client.audio.transcriptions.create(
            file=("audio.wav", f.read()),
            model="whisper-large-v3"
        )

    text = transcript.text
    print("📝 Transcript:", text)

    # Simple emotion detector using keywords
    emotion_scores = {
        "Happy": 0.0, "Sad": 0.0, "Angry": 0.0, "Fear": 0.0,
        "Neutral": 0.0, "Disgust": 0.0, "Surprise": 0.0
    }

    lower = text.lower()

    if any(w in lower for w in ["sad", "down", "tired", "upset"]):
        emotion_scores["Sad"] = 1.0
    elif any(w in lower for w in ["happy", "great", "good", "excited"]):
        emotion_scores["Happy"] = 1.0
    elif any(w in lower for w in ["angry", "mad", "furious"]):
        emotion_scores["Angry"] = 1.0
    elif any(w in lower for w in ["scared", "afraid", "fear"]):
        emotion_scores["Fear"] = 1.0
    else:
        emotion_scores["Neutral"] = 1.0

    return emotion_scores, text
