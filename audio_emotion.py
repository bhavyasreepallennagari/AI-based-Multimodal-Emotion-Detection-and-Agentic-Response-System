import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def predict_audio_emotion(audio_path):

    with open(audio_path, "rb") as file:
        transcription = client.audio.transcriptions.create(
            file=file,
            model="whisper-large-v3"
        )

    text = transcription.text

    prompt = f"Detect the emotion in this speech text. Respond with only one word.\n\n{text}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content.strip()