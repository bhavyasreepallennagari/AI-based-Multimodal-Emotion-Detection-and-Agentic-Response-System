import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write

# ==============================
# 🎧 FEATURE EXTRACTION
# ==============================
def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3)

    # Normalize audio (IMPORTANT FIX)
    audio = librosa.util.normalize(audio)

    rms = np.mean(librosa.feature.rms(y=audio))
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13).T, axis=0)

    return rms, zcr, mfcc


# ==============================
# 🧠 IMPROVED CLASSIFIER
# ==============================
def predict_audio_emotion(file_path):
    try:
        rms, zcr, mfcc = extract_features(file_path)

        print(f"DEBUG → RMS: {rms:.4f}, ZCR: {zcr:.4f}")

        # 🔥 Better calibrated logic
        if rms > 0.06:
            return "Angry"

        elif rms > 0.035:
            return "Happy"

        elif rms < 0.015:
            return "Sad"

        else:
            return "Neutral"

    except Exception as e:
        print("Audio error:", e)
        return "Neutral"


# ==============================
# 🎤 RECORD AUDIO
# ==============================
def record_and_predict_audio(duration=5):

    fs = 44100
    filename = "temp_audio.wav"

    print("🎤 Recording... Speak clearly")

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()

    write(filename, fs, recording)

    print("🔍 Processing audio...")

    return predict_audio_emotion(filename)