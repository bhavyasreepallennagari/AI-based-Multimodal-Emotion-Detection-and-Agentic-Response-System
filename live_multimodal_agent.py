"""
live_multimodal_agent.py
- Records video + audio simultaneously (user starts with 'r', stops with 'q')
- No time limit (user controls when to stop)
- After stopping: transcribe audio (Groq Whisper), analyze video frames (FER model),
  fuse audio+video emotions, call Groq agent for recommendations, TTS speak, open YouTube.
"""

import cv2
import numpy as np
import sounddevice as sd
import wavio
import threading
import queue
import time
import json
import webbrowser
import pyttsx3
from groq import Groq
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# --------------------------- CONFIG ---------------------------
GROQ_API_KEY = "GROQ_API_KEY"   # <<-- replace
MODEL_PATH = "fer2013_emotion_model.h5"   # ensure present
AUDIO_FILENAME = "live_recorded_audio.wav"
AUDIO_SR = 44100
AUDIO_CHANNELS = 1
VIDEO_FRAME_WIDTH = 640   # recommended; will use camera native if fails
VIDEO_FRAME_HEIGHT = 480

# weights for fusion (video heavier by default)
VIDEO_WEIGHT = 0.6
AUDIO_WEIGHT = 0.4

# emotion labels used by your FER model
EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# --------------------------- INIT ---------------------------
groq_client = Groq(api_key=GROQ_API_KEY)
model = load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# --------------------------- AUDIO THREAD ---------------------------
class AudioRecorder:
    def __init__(self, samplerate=AUDIO_SR, channels=AUDIO_CHANNELS):
        self.samplerate = samplerate
        self.channels = channels
        self._q = queue.Queue()
        self._stream = None
        self._running = False

    def _callback(self, indata, frames, time_info, status):
        # indata is shape (frames, channels)
        if status:
            # not fatal; print for debug
            print("[audio status]", status)
        # copy and put to queue
        self._q.put(indata.copy())

    def start(self):
        self._running = True
        self._stream = sd.InputStream(samplerate=self.samplerate,
                                      channels=self.channels,
                                      callback=self._callback,
                                      dtype='float32')
        self._stream.start()
        print("🟢 Audio recorder started.")

    def stop_and_save(self, filename=AUDIO_FILENAME):
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        # gather queue
        frames = []
        while not self._q.empty():
            frames.append(self._q.get())
        if len(frames) == 0:
            print("⚠️ No audio data captured.")
            # create 0.5s silent audio to avoid errors
            silent = np.zeros((int(0.5*self.samplerate), self.channels), dtype=np.float32)
            wavio.write(filename, silent, self.samplerate, sampwidth=2)
            return filename

        arr = np.concatenate(frames, axis=0)
        # normalize to prevent clipping
        maxv = np.max(np.abs(arr)) if np.max(np.abs(arr)) > 0 else 1.0
        arr = arr / maxv
        # wavio expects shape (n_samples, channels)
        wavio.write(filename, arr, self.samplerate, sampwidth=2)
        print(f"✅ Audio saved to {filename}")
        return filename

# --------------------------- VIDEO COLLECTION ---------------------------
def collect_video_frames(start_event, stop_event, frames_list):
    """
    Wait for start_event, then collect frames from webcam until stop_event is set.
    Frames are appended to frames_list (list of BGR images).
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return
    # attempt to set resolution (best-effort)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_FRAME_HEIGHT)

    print("📷 Video ready. Press 'r' in the display window to start recording, 'q' to stop.")
    recording = False

    start_time = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # show instructions overlay
        overlay = frame.copy()
        cv2.putText(overlay, "Press 'r' to start, 'q' to stop", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
        if recording:
            cv2.putText(overlay, "● Recording...", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)

        cv2.imshow("Live Multimodal Recorder", overlay)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r') and not recording:
            recording = True
            start_event.set()
            start_time = time.time()
            print("🎬 Recording started (video + audio). Speak whenever you're ready.")
        if recording:
            frames_list.append(frame.copy())

        if key == ord('q'):
            if recording:
                stop_event.set()
                print("⏹️ Stop signal received.")
            else:
                # if not recording and user presses q, just exit
                stop_event.set()
            break

    cap.release()
    cv2.destroyAllWindows()

# --------------------------- PROCESS VIDEO FRAMES ---------------------------
def analyze_video_emotion(frames):
    # accumulate scores over all faces across frames
    total_scores = {e: 0.0 for e in EMOTION_LABELS}
    face_count = 0

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            try:
                face = cv2.resize(face, (48,48))
            except Exception:
                continue
            face = face.astype("float")/255.0
            face = img_to_array(face)
            face = np.expand_dims(face, axis=0)
            preds = model.predict(face, verbose=0)[0]   # 7-class probabilities
            for i, e in enumerate(EMOTION_LABELS):
                total_scores[e] += float(preds[i])
            face_count += 1

    if face_count == 0:
        # no faces detected: return neutral fallback
        print("⚠️ No faces detected in video -> defaulting to Neutral for video.")
        video_scores = {e: 0.0 for e in EMOTION_LABELS}
        video_scores["Neutral"] = 1.0
        return video_scores

    # normalize
    s = sum(total_scores.values()) or 1.0
    video_scores = {e: round(total_scores[e]/s, 3) for e in EMOTION_LABELS}
    print("🎭 Video emotion aggregated:", video_scores)
    return video_scores

# --------------------------- PROCESS AUDIO (Whisper via Groq) ---------------------------
def transcribe_audio_and_map_emotion(audio_file):
    # send audio to Groq whisper transcription
    print("🧠 Transcribing audio (Groq Whisper)...")
    with open(audio_file, "rb") as f:
        resp = groq_client.audio.transcriptions.create(
            file=("audio.wav", f.read()),
            model="whisper-large-v3"
        )
    transcript_text = (resp.text or "").strip()
    print("📝 Transcript:", transcript_text)

    # simple keyword-based mapping (can be replaced with more advanced classifier)
    lower = transcript_text.lower()
    audio_scores = {e: 0.0 for e in EMOTION_LABELS}
    if any(x in lower for x in ["sad", "tired", "down", "depressed", "unhappy"]):
        audio_scores["Sad"] = 1.0
    elif any(x in lower for x in ["happy", "great", "good", "excited", "yay"]):
        audio_scores["Happy"] = 1.0
    elif any(x in lower for x in ["angry", "mad", "furious", "annoyed"]):
        audio_scores["Angry"] = 1.0
    elif any(x in lower for x in ["scared", "fear", "afraid"]):
        audio_scores["Fear"] = 1.0
    elif any(x in lower for x in ["surprise", "surprised", "wow"]):
        audio_scores["Surprise"] = 1.0
    else:
        audio_scores["Neutral"] = 1.0

    print("🎧 Audio emotion mapped:", audio_scores)
    return audio_scores, transcript_text

# --------------------------- FUSION ---------------------------
def fuse_scores(video_scores, audio_scores, vw=VIDEO_WEIGHT, aw=AUDIO_WEIGHT):
    fused = {}
    for e in EMOTION_LABELS:
        fused[e] = round(video_scores.get(e,0.0) * vw + audio_scores.get(e,0.0) * aw, 3)
    s = sum(fused.values()) or 1.0
    fused = {e: round(fused[e]/s, 3) for e in EMOTION_LABELS}
    dominant = max(fused, key=fused.get)
    print("🧩 Fused scores:", fused)
    print("🎯 Dominant emotion:", dominant)
    return fused, dominant

# --------------------------- AGENT (Groq LLM) ---------------------------
def call_groq_agent(emotion, transcript):
    prompt = f"""
You are an empathetic well-being assistant.
Detected emotion: {emotion}
User said: "{transcript}"

Tasks:
1) One-sentence reason why the user might feel this.
2) A short empathetic supportive message.
3) Suggest a short exercise.
4) Suggest a music search query (brief).
5) Provide a motivational quote.

Return pure JSON with keys:
emotion_reason, response_message, exercise, song_query, quote
"""
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role":"user","content":prompt}],
        temperature=0.7
    )
    content = resp.choices[0].message.content
    # extract JSON block
    start = content.find("{")
    end = content.rfind("}")+1
    json_text = content[start:end]
    data = json.loads(json_text)
    return data

# --------------------------- OUTPUT + TTS ---------------------------
def speak_and_open(result):
    msg = result.get("response_message","")
    quote = result.get("quote","")
    exercise = result.get("exercise","")
    song_query = result.get("song_query","")

    print("\n🧠 AGENT RESPONSE:")
    print("Message:", msg)
    print("Reason:", result.get("emotion_reason",""))
    print("Quote:", quote)
    print("Exercise:", exercise)
    print("Song search:", song_query)

    # speak
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(msg)
        engine.runAndWait()
    except Exception as e:
        print("[TTS error]", e)

    # open youtube search
    if song_query:
        url = f"https://www.youtube.com/results?search_query={song_query.replace(' ','+')}"
        webbrowser.open(url)

# --------------------------- MASTER RUN ---------------------------
def run_live_multimodal():
    start_event = threading.Event()
    stop_event = threading.Event()
    frames = []

    audio_rec = AudioRecorder(samplerate=AUDIO_SR, channels=AUDIO_CHANNELS)

    # start video thread (handles user key events in window)
    video_t = threading.Thread(target=collect_video_frames, args=(start_event, stop_event, frames), daemon=True)
    video_t.start()

    # wait until user presses 'r' to start (collect_video_frames will set start_event)
    start_event.wait()
    # start audio recording
    audio_rec.start()

    # wait until stop_event is set by pressing 'q'
    stop_event.wait()
    # stop audio and save
    audio_file = audio_rec.stop_and_save(AUDIO_FILENAME)

    # analyze video/audio
    video_scores = analyze_video_emotion(frames)
    audio_scores, transcript = transcribe_audio_and_map_emotion(audio_file)

    fused_scores, dominant = fuse_scores(video_scores, audio_scores, vw=VIDEO_WEIGHT, aw=AUDIO_WEIGHT)

    agent_response = call_groq_agent(dominant, transcript)
    speak_and_open(agent_response)

    print("\n✅ Done. You can run again whenever ready.")

if __name__ == "__main__":
    run_live_multimodal()
