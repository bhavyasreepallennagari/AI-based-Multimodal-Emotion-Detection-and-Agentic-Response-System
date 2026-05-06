import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("fer2013_emotion_model.h5")

labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

face = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def predict_video(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face.detectMultiScale(gray,1.3,5)

    if len(faces)==0:
        return "Neutral"

    x,y,w,h = faces[0]
    roi = gray[y:y+h,x:x+w]
    roi = cv2.resize(roi,(48,48))/255.0
    roi = roi.reshape(1,48,48,1)

    pred = model.predict(roi,verbose=0)
    return labels[np.argmax(pred)]