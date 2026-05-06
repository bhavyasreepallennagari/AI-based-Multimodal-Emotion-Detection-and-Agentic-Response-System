
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import your modules
from text_emotion import predict_text_emotion
from audio_emotion import predict_audio_emotion
from video_emotion import predict_video_emotion
from fusion import fuse_emotions

# -----------------------------
# SAMPLE TEST DATA (MANUAL)
# -----------------------------

test_data = [
    {"text": "I am very happy today", "audio": "temp_audio.wav", "true": "Happy"},
    {"text": "I feel so sad and lonely", "audio": "temp_audio.wav", "true": "Sad"},
    {"text": "I am really angry right now", "audio": "temp_audio.wav", "true": "Angry"},
    {"text": "I am surprised by this news", "audio": "temp_audio.wav", "true": "Surprise"},
    {"text": "I am scared of this situation", "audio": "temp_audio.wav", "true": "Fear"},
]

# -----------------------------
# STORAGE
# -----------------------------

y_true = []
text_preds = []
audio_preds = []
video_preds = []
fusion_preds = []

# -----------------------------
# RUN TESTS
# -----------------------------

for item in test_data:
    text = item["text"]
    audio_file = item["audio"]
    true_emotion = item["true"]

    try:
        text_em = predict_text_emotion(text)
    except:
        text_em = "Neutral"

    try:
        audio_em = predict_audio_emotion(audio_file)
    except:
        audio_em = "Neutral"

    try:
        video_em = predict_video_emotion()
    except:
        video_em = "Neutral"

    fusion_em = fuse_emotions(text_em, audio_em, video_em)

    # Store
    y_true.append(true_emotion)
    text_preds.append(text_em)
    audio_preds.append(audio_em)
    video_preds.append(video_em)
    fusion_preds.append(fusion_em)

# -----------------------------
# FUNCTION TO CALCULATE METRICS
# -----------------------------

def evaluate(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    print(f"\n{name} Performance:")
    print(f"Accuracy  : {acc:.2f}")
    print(f"Precision : {prec:.2f}")
    print(f"Recall    : {rec:.2f}")
    print(f"F1 Score  : {f1:.2f}")

    return acc, prec, rec, f1

# -----------------------------
# RESULTS
# -----------------------------

text_metrics = evaluate("Text Model", y_true, text_preds)
audio_metrics = evaluate("Audio Model", y_true, audio_preds)
video_metrics = evaluate("Video Model", y_true, video_preds)
fusion_metrics = evaluate("Fusion Model", y_true, fusion_preds)
