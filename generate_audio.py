
from gtts import gTTS

samples = {
    "happy.wav": "I am very happy today",
    "sad.wav": "I feel very sad and lonely",
    "angry.wav": "I am really angry right now",
    "fear.wav": "I am scared of this situation",
    "surprise.wav": "Wow this is really surprising",
    "neutral.wav": "I am just going through my day"
}

for file, text in samples.items():
    tts = gTTS(text=text, lang='en')
    tts.save(file)

print("Audio files generated successfully!")
