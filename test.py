from deepface import DeepFace
import cv2
import os
import numpy as np
import uuid

MODEL_NAME = "VGG-Face"
THRESHOLD = 0.0

known_folder = "known"
known_embeddings = {}

print("Encoding known faces...")
for file in os.listdir(known_folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        name = os.path.splitext(file)[0]
        img_path = os.path.join(known_folder, file)
        face = DeepFace.extract_faces(
            img_path,
            detector_backend="retinaface",
            enforce_detection=False
        )[0]["face"]
        face = (face * 255).astype("uint8")
        face = cv2.resize(face, (160, 160))

        temp = f"temp_{uuid.uuid4().hex}.jpg"
        cv2.imwrite(temp, cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        embedding = DeepFace.represent(
            temp, model_name=MODEL_NAME, detector_backend="skip"
        )[0]["embedding"]
        os.remove(temp)
        known_embeddings[name] = np.array(embedding)
print("Loaded:", known_embeddings.keys())
faces = DeepFace.extract_faces("group.jpg", detector_backend="retinaface")
print("Detected faces:", len(faces))
seen = set()
for data in faces:
    face = data["face"]
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, (160, 160))
    face = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
    temp = f"temp_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(temp, cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    embedding = DeepFace.represent(
        temp, model_name=MODEL_NAME, detector_backend="skip"
    )[0]["embedding"]
    os.remove(temp)
    emb = np.array(embedding)
    for name, known_emb in known_embeddings.items():
        dist = np.dot(emb, known_emb) / (np.linalg.norm(emb) * np.linalg.norm(known_emb))
        if dist > THRESHOLD and name not in seen:
            print(f"[MATCH] {name} (distance: {dist:.4f})")
            seen.add(name)

missing = set(known_embeddings.keys()) - seen
print("\n---------------------")
print("Seen:", list(seen))
print("Missing:", list(missing))
print("---------------------")
