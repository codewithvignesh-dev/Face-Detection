import os
import cv2
import uuid
import pickle
import numpy as np
from deepface import DeepFace

MODEL_NAME = "VGG-Face"
known_folder = "known"
THRESHOLD = 0.10
known_embeddings = {}

print("Encoding known faces...")
for file in os.listdir(known_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        name = os.path.splitext(file)[0]
        img_path = os.path.join(known_folder, file)
        faces = DeepFace.extract_faces(
            img_path,
            detector_backend="retinaface",
            enforce_detection=False
        )
        if len(faces) == 0:
            print("No face found in:", file)
            continue
        face = faces[0]["face"]
        face = (face * 255).astype("uint8")
        face = cv2.resize(face, (160, 160))
        face_gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
        face_gray = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
        temp = f"temp_{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp, cv2.cvtColor(face_gray, cv2.COLOR_BGR2RGB))
        embedding = DeepFace.represent(
            temp,
            model_name=MODEL_NAME,
            detector_backend="skip"
        )[0]["embedding"]
        os.remove(temp)
        known_embeddings[name] = np.array(embedding)
        print("Encoded:", name)

with open("known_faces.pkl", "wb") as f:
    pickle.dump(known_embeddings, f)
print("\nSaved embeddings to known_faces.pkl")
