import os
import json
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_agent_plan(emotion):

    prompt = f"""
    The user is feeling {emotion}.

    You are an emotional support AI agent.

    Decide the best intervention strategy.

    Choose from:
    - joke
    - motivational_quote
    - breathing_exercise
    - calming_music
    - mixed

    Return your response strictly in JSON format:

    {{
      "intervention_type": "...",
      "message": "...",
      "youtube_query": "...",
      "reason": "..."
    }}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
    )

    content = response.choices[0].message.content

    try:
        return json.loads(content)
    except:
        return {
            "intervention_type": "motivational_quote",
            "message": content,
            "youtube_query": "calming music playlist",
            "reason": "Fallback response"
        }