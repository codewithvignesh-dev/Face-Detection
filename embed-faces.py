import os
import cv2
import uuid
import pickle
import numpy as np
from deepface import DeepFace

MODEL_NAME = "VGG-Face"
KNOWN_ROOT = "known"
EMBEDDING_FILE = "known_faces.pkl"
TEMP_SIZE = (160, 160)


def preprocess_face(face):
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, TEMP_SIZE)
    gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_embedding(face_img):
    temp = f"temp_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(temp, cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
    try:
        emb = DeepFace.represent(temp, model_name=MODEL_NAME, detector_backend="skip")[0]["embedding"]
    except:
        os.remove(temp)
        return None
    os.remove(temp)
    return np.array(emb)


def encode_known_faces():
    known_embeddings = {}
    print("\nEncoding Known People:")
    print("------------------------------------------")
    for person in os.listdir(KNOWN_ROOT):
        person_path = os.path.join(KNOWN_ROOT, person)
        if not os.path.isdir(person_path):
            continue
        print(f"\nProcessing: {person}")
        known_embeddings[person.lower()] = []
        for file in os.listdir(person_path):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(person_path, file)
            try:
                faces = DeepFace.extract_faces(img_path, detector_backend="retinaface",
                                               enforce_detection=False)
            except:
                continue
            if not faces:
                print(f"[NO FACE] {file}")
                continue
            face_img = preprocess_face(faces[0]["face"])
            emb = compute_embedding(face_img)
            if emb is not None:
                known_embeddings[person.lower()].append(emb)
                print(f"[OK] {file}")
        if not known_embeddings[person.lower()]:
            del known_embeddings[person.lower()]
            print(f"[SKIPPED] No valid faces for: {person}")
    with open(EMBEDDING_FILE, "wb") as f:
        pickle.dump(known_embeddings, f)
    print("\n------------------------------------------")
    print(f"Saved → {EMBEDDING_FILE}")
    print(f"Total Persons Encoded: {len(known_embeddings)}")
    print("------------------------------------------")


if __name__ == "__main__":
    encode_known_faces()
