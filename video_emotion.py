import cv2
import numpy as np
import random

# Try importing TensorFlow model
try:
    from tensorflow.keras.models import load_model

    model = load_model("fer2013_emotion_model.h5")
    MODEL_LOADED = True

    print("✅ Emotion model loaded successfully")

except Exception as e:

    print("⚠️ Model not found or failed to load")
    print("Error:", e)

    MODEL_LOADED = False


# Emotion labels
labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]


# Load face detector
face = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# Main prediction function
def predict_video(frame):

    try:

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        # No face detected
        if len(faces) == 0:
            return "Neutral"

        x, y, w, h = faces[0]

        roi = gray[y:y+h, x:x+w]

        roi = cv2.resize(roi, (48, 48))

        roi = roi / 255.0

        roi = roi.reshape(1, 48, 48, 1)

        # If model exists → real prediction
        if MODEL_LOADED:

            prediction = model.predict(roi, verbose=0)

            emotion = labels[np.argmax(prediction)]

            return emotion

        # Fallback dummy prediction
        else:

            emotion = random.choice(labels)

            return emotion

    except Exception as e:

        print("❌ Video Prediction Error:", e)

        return "Neutral"


# Webcam test
def test_camera():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("❌ Cannot access webcam")

        return

    print("📷 Webcam opened successfully")
    print("Press Q to quit")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        emotion = predict_video(frame)

        cv2.putText(
            frame,
            f"Emotion: {emotion}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

    cv2.destroyAllWindows()


# Run directly
if __name__ == "__main__":
    test_camera()