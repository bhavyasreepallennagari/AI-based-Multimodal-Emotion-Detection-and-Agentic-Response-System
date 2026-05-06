import json

from text_emotion import predict_text_emotion
from audio_emotion import predict_audio_emotion
from video_emotion import predict_video_emotion
from fusion import fuse_emotions

import cv2


def evaluate():

    with open("test_data.json", "r") as f:
        data = json.load(f)

    total = len(data)

    text_correct = 0
    audio_correct = 0
    video_correct = 0
    fusion_correct = 0

    for sample in data:

        label = sample["label"]

        # TEXT
        text_pred = predict_text_emotion(sample["text"])
        if text_pred == label:
            text_correct += 1

        # AUDIO
        audio_pred = predict_audio_emotion(sample["audio"])
        if audio_pred == label:
            audio_correct += 1

        # VIDEO
        frame = cv2.imread(sample["image"])
        video_pred = predict_video_emotion(frame)
        if video_pred == label:
            video_correct += 1

        # FUSION
        final_pred = fuse_emotions(video_pred, audio_pred)
        if final_pred == label:
            fusion_correct += 1

        print("\nSample:")
        print("Actual:", label)
        print("Text:", text_pred)
        print("Audio:", audio_pred)
        print("Video:", video_pred)
        print("Final:", final_pred)

    print("\n===== RESULTS =====")
    print(f"Text Accuracy: {text_correct / total:.2f}")
    print(f"Audio Accuracy: {audio_correct / total:.2f}")
    print(f"Video Accuracy: {video_correct / total:.2f}")
    print(f"Fusion Accuracy: {fusion_correct / total:.2f}")


if __name__ == "__main__":
    evaluate()