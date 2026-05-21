import os
import json
import re
import numpy as np
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Record audio from microphone
def record_audio(duration=5):
    fs = 44100

    print("\n🎤 Speak now...")

    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype='float32'
    )

    sd.wait()

    audio_file = "temp.wav"

    sf.write(audio_file, recording, fs)

    print("✅ Recording completed")

    return audio_file


# Convert speech to text
def speech_to_text(file):
    recognizer = sr.Recognizer()

    with sr.AudioFile(file) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)

        print("🗣️ Recognized Text:", text)

        return text

    except Exception as e:
        print("❌ Speech Recognition Error:", e)
        return ""


# Detect emotion using Groq LLM
def detect_emotion(text):

    prompt = f"""
    Analyze the emotion in the following text.

    Text: "{text}"

    Return ONLY valid JSON in this format:

    {{
      "emotion": "Angry or Happy or Sad or Fear or Neutral",
      "confidence": 0.95
    }}
    """

    try:

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        raw_output = response.choices[0].message.content

        print("\n🤖 Raw LLM Response:")
        print(raw_output)

        match = re.search(r'\{.*\}', raw_output, re.DOTALL)

        if match:
            result = json.loads(match.group(0))

            emotion = result.get("emotion", "Neutral")
            confidence = result.get("confidence", 0.5)

            return emotion, confidence

    except Exception as e:
        print("❌ Emotion Detection Error:", e)

    return "Neutral", 0.5


# Main prediction function
def predict_audio():

    audio_file = record_audio(duration=5)

    text = speech_to_text(audio_file)

    if not text:
        print("⚠️ No speech detected")
        return "Neutral", 0.5

    emotion, confidence = detect_emotion(text)

    print("\n🎯 Final Prediction")
    print("Emotion:", emotion)
    print("Confidence:", confidence)

    return emotion, confidence


# Run the script
if __name__ == "__main__":
    predict_audio()