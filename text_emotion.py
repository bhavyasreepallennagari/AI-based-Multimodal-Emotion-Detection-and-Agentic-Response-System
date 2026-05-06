import os
import json
from groq import Groq

# ==============================
# 🔐 INIT GROQ
# ==============================
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ==============================
# 🧠 MEMORY
# ==============================
emotion_history = []


# ==============================
# 🤖 GROQ TEXT EMOTION
# ==============================
def detect_text_emotion(text):

    if not text.strip():
        return {
            "emotion": "Neutral",
            "confidence": 0.0,
            "reason": "Empty input"
        }

    prompt = f"""
    Analyze the emotional state of the user.

    Text: "{text}"

    Return ONLY valid JSON:

    {{
        "emotion": "Angry or Happy or Sad or Fear or Neutral",
        "confidence": number between 0 and 1,
        "reason": "short explanation"
    }}
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
        )

        raw_output = response.choices[0].message.content.strip()
        print("🔍 Raw Output:", raw_output)

        # 🔥 CLEAN JSON
        clean_output = raw_output

        if clean_output.startswith("```"):
            clean_output = clean_output.split("```")[1]

        if clean_output.startswith("json"):
            clean_output = clean_output.replace("json", "", 1).strip()

        try:
            data = json.loads(clean_output)
            return data

        except:
            # fallback parsing
            raw_lower = raw_output.lower()

            if "happy" in raw_lower:
                emotion = "Happy"
            elif "sad" in raw_lower:
                emotion = "Sad"
            elif "angry" in raw_lower:
                emotion = "Angry"
            elif "fear" in raw_lower:
                emotion = "Fear"
            else:
                emotion = "Neutral"

            return {
                "emotion": emotion,
                "confidence": 0.5,
                "reason": "Fallback parsing used"
            }

    except Exception as e:
        print("❌ Groq error:", e)
        return {
            "emotion": "Neutral",
            "confidence": 0.0,
            "reason": "API failure"
        }


# ==============================
# 🧠 SMOOTHING
# ==============================
def smooth_emotion(current_emotion):
    emotion_history.append(current_emotion)

    if len(emotion_history) > 5:
        emotion_history.pop(0)

    recent = emotion_history[-3:]

    if current_emotion in ["Angry", "Sad", "Fear"]:
        return current_emotion

    if current_emotion == "Neutral":
        if any(e in ["Angry", "Sad", "Fear"] for e in recent):
            return max(set(recent), key=recent.count)
        return "Neutral"

    if current_emotion == "Happy":
        if any(e in ["Sad", "Angry"] for e in recent):
            return current_emotion
        return "Happy"

    return current_emotion


# ==============================
# 🎯 PIPELINE
# ==============================
def predict_text_emotion():

    while True:
        text = input("\n📝 Enter your text (or type 'exit'): ")

        if text.lower() == "exit":
            break

        result = detect_text_emotion(text)
        smoothed = smooth_emotion(result["emotion"])

        print("\n🎯 Emotion:", result["emotion"])
        print("📊 Confidence:", result["confidence"])
        print("🧠 Reason:", result["reason"])
        print("🔁 Smoothed Emotion:", smoothed)


# ==============================
# 🚀 MAIN
# ==============================
if __name__ == "__main__":
    print("🚀 Text Emotion System (Groq-powered)")
    predict_text_emotion()