import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque, Counter
import time
from datetime import datetime
import csv

# Load model
model = load_model("models/emotion_model.h5")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Face detector
face_cascade = cv2.CascadeClassifier("haarcascade/haarcascade_frontalface_default.xml")

# Smoothing window
emotion_window = deque(maxlen=5)

# 🔥 ================= INSTRUCTION SCREEN =================
instruction_img = np.zeros((400, 700, 3), dtype=np.uint8)

cv2.putText(instruction_img, "Emotion Detection System", (120, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

cv2.putText(instruction_img, "Precautions:", (50, 120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

cv2.putText(instruction_img, "- Ensure proper lighting", (50, 170),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

cv2.putText(instruction_img, "- Keep face clearly visible", (50, 210),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

cv2.putText(instruction_img, "- Avoid multiple faces", (50, 250),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

cv2.putText(instruction_img, "- Sit in front of camera", (50, 290),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

cv2.putText(instruction_img, "Press 'S' to Start", (180, 350),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

while True:
    cv2.imshow("Instructions", instruction_img)
    if cv2.waitKey(1) & 0xFF == ord('s'):
        break

cv2.destroyWindow("Instructions")

# 🔥 ================= FILE SETUP =================
file = open("emotion_log.csv", "w", newline='')
writer = csv.writer(file)
writer.writerow(["Time", "Emotion"])  # removed Confidence column

last_log_time = time.time()

current_emotion = "None"

# Camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(gray, 1.3, 6)

    for (x, y, w, h) in faces:

        if w < 80 or h < 80:
            continue

        face = gray[y:y+h, x:x+w]
        face = cv2.equalizeHist(face)

        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        preds = model.predict(face, verbose=0)[0]

        # 🔥 Balanced boosting (fixed)
        preds[0] *= 1.1   # Angry
        preds[1] *= 1.2   # Disgust
        preds[2] *= 1.2   # Fear
        preds[3] *= 1.2   # Happy
        preds[5] *= 1.0   # Surprise

        # 🔥 KEY FIX
        preds[6] *= 1.0   # Neutral (moderate boost)
        preds[4] *= 1.7   # Sad (reduce strongly)

        top2 = preds.argsort()[-2:][::-1]

        emotion1 = emotion_labels[top2[0]]
        emotion2 = emotion_labels[top2[1]]

        conf1 = preds[top2[0]]
        conf2 = preds[top2[1]]

        # Decision logic
        if conf1 < 0.40:
            emotion = emotion_window[-1] if len(emotion_window) > 0 else emotion1

        elif emotion1 == "Sad" and emotion2 in ["Fear", "Disgust", "Angry"]:
            emotion = emotion2 if conf2 > 0.30 else emotion1

        elif abs(conf1 - conf2) < 0.10:
            emotion = emotion2 if emotion2 in ["Fear", "Disgust", "Angry"] else emotion1

        else:
            emotion = emotion1

        # Smoothing
        emotion_window.append(emotion)
        emotion = Counter(emotion_window).most_common(1)[0][0]

        # 🔥 Save current emotion for logging
        current_emotion = emotion

        # Draw (removed confidence %)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame,
                    f"{emotion}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2)

    # 🔥 LOG EVERY 1 SECOND
    if time.time() - last_log_time >= 1:
        timestamp = datetime.now().strftime("%H:%M:%S")
        writer.writerow([timestamp, current_emotion])
        last_log_time = time.time()

    cv2.imshow("Realtime Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
file.close()
cap.release()
cv2.destroyAllWindows()