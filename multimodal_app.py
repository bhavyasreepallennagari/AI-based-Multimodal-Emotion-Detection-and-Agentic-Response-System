import cv2
import threading
from audio_emotion import predict_audio
from video_emotion import predict_video
from fusion import fuse


# ==============================
# 🎤 AUDIO THREAD
# ==============================
audio_result = ("Neutral", 0.5)

def audio_worker():
    global audio_result
    audio_result = predict_audio()


# ==============================
# 🎥 MAIN APP
# ==============================
def run():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not working")
        return

    print("\n🎥 Camera started...")
    print("👉 Press SPACE to analyze (talk while camera is ON)")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Live Camera", frame)

        key = cv2.waitKey(1)

        # 🔥 Press SPACE to analyze
        if key == 32:

            print("\n📸 Capturing + Listening...")

            # Start audio in background
            thread = threading.Thread(target=audio_worker)
            thread.start()

            # Capture video emotion immediately
            video_emotion = predict_video(frame)
            print("🎥 Video Emotion:", video_emotion)

            # Wait for audio to finish
            thread.join()

            audio_emotion, audio_conf = audio_result
            print("🎤 Audio Emotion:", audio_emotion)

            # Fusion
            final = fuse(video_emotion, audio_emotion, audio_conf)

            print("\n🔥 FINAL EMOTION:", final)
            print("\n-----------------------------")

        # Exit
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()