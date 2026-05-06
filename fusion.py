def fuse(video_emotion, audio_emotion, audio_conf):

    print(f"\n🧠 Fusion → Video:{video_emotion}, Audio:{audio_emotion}")

    # Same → return
    if video_emotion == audio_emotion:
        return video_emotion

    # Audio strong → trust audio
    if audio_conf > 0.7:
        return audio_emotion

    # Video strong → trust video
    if video_emotion in ["Angry","Sad","Fear"]:
        return video_emotion

    return audio_emotion