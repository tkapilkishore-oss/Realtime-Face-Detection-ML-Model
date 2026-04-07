import cv2
import numpy as np
import requests
import json
import base64

# ================= CONFIG =================

API_KEY = "MY_GEMINI_API_KEY"  # 🔴 PUT YOUR GEMINI API KEY HERE
WAKE_WORD = "jarvis"

# ================= INSIGHTFACE =================

from insightface.app import FaceAnalysis

print("Loading Face Model...")
face_app = FaceAnalysis(name='buffalo_l')
face_app.prepare(ctx_id=-1)
print("Model Loaded!")

GENDER_MAP = {0: 'Female', 1: 'Male'}

# ================= CAMERA =================

video = cv2.VideoCapture(0)

if not video.isOpened():
    print("❌ Camera not working")
    exit()

# ================= MAIN LOOP =================

while True:
    ret, frame = video.read()
    if not ret:
     break
    faces = face_app.get(frame)

    for face in faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        age = int(face.age)
        gender = GENDER_MAP.get(int(face.gender), "Unknown")

        label = f"{gender}, Age: {age}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,165,255), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Jarvis Vision", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    video.release()
    cv2.destroyAllWindows()
