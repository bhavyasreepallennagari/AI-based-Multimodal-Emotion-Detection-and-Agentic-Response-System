import os
import json
import webbrowser
import urllib.parse

import pyttsx3
from groq import Groq

# ================= INIT =================
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

engine = pyttsx3.init()
engine.setProperty('rate', 170)

MEMORY_FILE = "memory.json"


# ================= MEMORY =================
def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


def save_memory(data):
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ================= SPEAK =================
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except:
        pass


# ================= STRATEGY =================
emotion_strategy = {
    "Sad": "Provide comfort, calm support, and emotional relief",
    "Angry": "Release tension and reduce stress",
    "Happy": "Enhance and celebrate positivity",
    "Fear": "Provide reassurance and grounding",
    "Neutral": "Light engagement and mild motivation",
    "Surprise": "Adaptive and light response",
    "Disgust": "Shift focus positively"
}


# ================= CONTEXT =================
def build_context(user_id, current_emotion):

    data = load_memory()

    if user_id not in data:
        data[user_id] = []

    data[user_id].append(current_emotion)

    # Keep last 10
    data[user_id] = data[user_id][-10:]

    save_memory(data)

    history = data[user_id]

    counts = {}
    for e in history:
        counts[e] = counts.get(e, 0) + 1

    dominant = max(counts, key=counts.get)

    intensity = "low"
    if counts.get(current_emotion, 0) > 3:
        intensity = "high"

    return {
        "history": history,
        "dominant": dominant,
        "current": current_emotion,
        "intensity": intensity
    }


# ================= GENERATE PLAN =================
def generate_agent_plan(user_id, emotion):

    context = build_context(user_id, emotion)

    prompt = f"""
You are an explainable emotional AI assistant.

USER: {user_id}

CURRENT EMOTION: {context['current']}
HISTORY: {context['history']}
DOMINANT: {context['dominant']}
INTENSITY: {context['intensity']}

STRATEGY: {emotion_strategy.get(context['current'], "")}

Rules:
- Match tone EXACTLY to emotion
- Do NOT treat happy as sad
- Angry → release
- Happy → energize
- Sad → comfort
- Adapt to user history
- Avoid repetition
- Be natural and concise

Return JSON:

{{
  "intervention_type": "...",
  "message": "...",
  "youtube_query": "...",
  "secondary_action": "...",

  "confidence": "...",
  "decision_path": "...",
  "context_summary": "...",
  "why_this_action": "...",

  "reason": "..."
}}
"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
        )

        content = response.choices[0].message.content.strip()

        start = content.find("{")
        end = content.rfind("}") + 1

        return json.loads(content[start:end])

    except Exception as e:
        print("LLM error:", e)

        return {
            "intervention_type": "calming_music",
            "message": "Let's relax and take a breath.",
            "youtube_query": "relaxing music",
            "secondary_action": None,

            "confidence": "low",
            "decision_path": "fallback",
            "context_summary": "fallback context",
            "why_this_action": "default safe response",

            "reason": "fallback"
        }


# ================= EXECUTION =================
def execute_agent_plan(plan):

    primary = plan.get("intervention_type")
    secondary = plan.get("secondary_action")
    message = plan.get("message")
    query = plan.get("youtube_query")

    print("\n🤖 Agent Action:", primary)

    speak(message)

    def open_youtube(q):
        if not q:
            return
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}"
        webbrowser.open(url)

    try:
        # ===== PRIMARY =====
        if primary == "calming_music":
            open_youtube(query or "relaxing calming music")

        elif primary == "breathing_exercise":
            speak("Let's slow down your breathing.")
            open_youtube("guided breathing exercise")

        elif primary == "motivational_quote":
            open_youtube("motivational speech powerful")

        elif primary == "joke":
            open_youtube("funny videos compilation")

        elif primary == "mixed":
            speak("Let's take this step by step.")
            open_youtube(query or "uplifting music")

        # ===== SECONDARY =====
        if secondary:
            print("🔁 Secondary:", secondary)

            if secondary == "motivational_quote":
                open_youtube("positive affirmations")

            elif secondary == "calming_music":
                open_youtube("soft piano relaxing music")

            elif secondary == "breathing_exercise":
                open_youtube("deep breathing exercise")

    except Exception as e:
        print("Browser error:", e)

    return message


# ================= PIPELINE =================
def run_agent(user_id, emotion):
    plan = generate_agent_plan(user_id, emotion)
    message = execute_agent_plan(plan)
    return plan, message


# ================= TEST =================
if __name__ == "__main__":

    user = input("Enter user id: ")

    print("\nEnter emotions (Sad, Happy, Angry, Fear, Neutral)")
    print("Type 'exit' to stop\n")

    while True:
        emotion = input("👉 Emotion: ")

        if emotion.lower() == "exit":
            break

        plan, msg = run_agent(user, emotion)

        print("\n🧠 EXPLAINABLE OUTPUT:\n")

        print("Emotion:", emotion)
        print("Context:", plan.get("context_summary"))
        print("Decision Path:", plan.get("decision_path"))
        print("Confidence:", plan.get("confidence"))

        print("\nWhy this action:")
        print(plan.get("why_this_action"))

        print("\nFinal Action:", plan.get("intervention_type"))
        print("Message:", msg)