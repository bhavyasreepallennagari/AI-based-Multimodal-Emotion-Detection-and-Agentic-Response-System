import os, json, re
import numpy as np
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def record_audio(duration=5):
    fs = 44100
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    sf.write("temp.wav", recording, fs)
    return "temp.wav"

def speech_to_text(file):
    r = sr.Recognizer()
    with sr.AudioFile(file) as source:
        audio = r.record(source)
    try:
        return r.recognize_google(audio)
    except:
        return ""

def detect_emotion(text):
    prompt = f"""
    Text: "{text}"

    Return JSON:
    {{
      "emotion": "Angry or Happy or Sad or Fear or Neutral",
      "confidence": 0-1
    }}
    """

    try:
        res = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
        )

        raw = res.choices[0].message.content
        match = re.search(r'\{.*\}', raw, re.DOTALL)

        if match:
            return json.loads(match.group(0))

    except:
        pass

    return {"emotion": "Neutral", "confidence": 0.5}


def predict_audio():
    print("\n🎤 Speak now...")
    file = record_audio()
    text = speech_to_text(file)

    print("🗣️ Text:", text)

    if not text:
        return "Neutral", 0.5

    result = detect_emotion(text)

    print("🎤 Audio Emotion:", result["emotion"])
    return result["emotion"], result["confidence"]