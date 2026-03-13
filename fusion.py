import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def fuse_emotions(video_emotion, audio_emotion):

    if video_emotion == "No Face Detected":
        return audio_emotion

    if video_emotion == audio_emotion:
        return video_emotion

    prompt = f"""
    Facial emotion: {video_emotion}
    Vocal emotion: {audio_emotion}

    Based on both signals, determine the overall emotional state in one word.
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content.strip()