from text_emotion import predict_text_emotion
from audio_emotion import predict_audio_emotion
from video_emotion import predict_video_emotion
import cv2


def test_text():
    print("\n📝 TEXT TEST MODE")
    while True:
        text = input("Enter text (or 'exit'): ")

        if text.lower() == "exit":
            break

        emotion = predict_text_emotion(text)
        print("Detected Emotion:", emotion)


def test_audio():
    print("\n🎤 AUDIO TEST MODE")

    file = input("Enter audio file path (wav): ")

    emotion = predict_audio_emotion(file)
    print("Detected Emotion:", emotion)


def test_video():
    import cv2

    print("\n🎥 LIVE VIDEO TEST MODE")
    print("Press 'q' to stop\n")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not working")
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        emotion = predict_video_emotion(frame)

        # Show emotion on screen
        cv2.putText(
            frame,
            f"Emotion: {emotion}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Emotion Detection (Press q to exit)", frame)

        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    while True:
        print("\n====== SELECT MODE ======")
        print("1. Text")
        print("2. Audio")
        print("3. Video")
        print("4. Exit")

        choice = input("Choose: ")

        if choice == "1":
            test_text()

        elif choice == "2":
            test_audio()

        elif choice == "3":
            test_video()

        elif choice == "4":
            break

        else:
            print("Invalid choice")


if __name__ == "__main__":
    main()