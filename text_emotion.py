import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def predict_text_emotion(text):

    if not text:
        return "No Text Provided"

    prompt = f"Detect the emotion in this text. Respond with only one word.\n\n{text}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content.strip()