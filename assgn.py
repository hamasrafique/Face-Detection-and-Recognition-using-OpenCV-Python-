import cv2
import os
import numpy as np
import time

NAME = "Hamas"
DATASET = "dataset"
NUM_IMAGES = 10
THRESHOLD = 70   # lower = stricter

if not os.path.exists(DATASET):
    os.makedirs(DATASET)

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# ================= CAPTURE PHASE =================
cap = cv2.VideoCapture(0)
count = 0

print("Look at the camera...")

while count < NUM_IMAGES:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        cv2.imwrite(f"{DATASET}/{count}.jpg", face)
        count += 1
        time.sleep(0.3)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Capturing Faces", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= TRAIN PHASE =================
train_faces = []

for img in os.listdir(DATASET):
    face = cv2.imread(f"{DATASET}/{img}", 0)
    train_faces.append(face)

train_faces = np.array(train_faces)
print("Training completed")

# ================= RECOGNITION PHASE =================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        diffs = [np.mean(np.abs(face - tf)) for tf in train_faces]
        score = min(diffs)

        if score < THRESHOLD:
            name = NAME
        else:
            name = "Unknown"

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, f"{name}",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
