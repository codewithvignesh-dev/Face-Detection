"""
==========================================================
 Face Encoder - Known People Embedding Generator
 Author      : CodeWithVignesh
 Version     : 2.1 (Optimized)
 Description : Reads all images from the 'known' folder,
               detects faces, preprocesses them, computes
               embeddings using DeepFace, and stores them
               in known_faces.pkl
==========================================================
"""

import os
import cv2
import uuid
import pickle
import numpy as np
from deepface import DeepFace

# --------------------------------------------------------
# CONFIG
# --------------------------------------------------------
MODEL_NAME = "VGG-Face"
KNOWN_FOLDER = "known"
EMBEDDING_FILE = "known_faces.pkl"
TEMP_SIZE = (160, 160)


# --------------------------------------------------------
# UTILITIES
# --------------------------------------------------------
def preprocess_face(face):
    """Resize + grayscale + histogram equalize."""
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, TEMP_SIZE)
    gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_embedding(face_img):
    """Compute embedding using temporary file."""
    temp = f"temp_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(temp, cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

    try:
        embedding = DeepFace.represent(
            temp,
            model_name=MODEL_NAME,
            detector_backend="skip"
        )[0]["embedding"]
    except:
        os.remove(temp)
        return None

    os.remove(temp)
    return np.array(embedding)


# --------------------------------------------------------
# MAIN ENCODER
# --------------------------------------------------------
def encode_known_faces():
    known_embeddings = {}
    print("\nEncoding known faces:", KNOWN_FOLDER)
    print("------------------------------------------------")

    for file in os.listdir(KNOWN_FOLDER):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        name = os.path.splitext(file)[0]
        img_path = os.path.join(KNOWN_FOLDER, file)

        faces = DeepFace.extract_faces(
            img_path,
            detector_backend="retinaface",
            enforce_detection=False
        )

        if not faces:
            print(f"[SKIPPED] No face in: {file}")
            continue

        face_img = preprocess_face(faces[0]["face"])
        embedding = compute_embedding(face_img)

        if embedding is None:
            print(f"[ERROR] Failed embedding for: {file}")
            continue

        known_embeddings[name] = embedding
        print(f"[OK] Encoded: {name}")

    # Save all embeddings
    with open(EMBEDDING_FILE, "wb") as f:
        pickle.dump(known_embeddings, f)

    print("\n------------------------------------------------")
    print(f"Saved → {EMBEDDING_FILE}")
    print("Total encoded:", len(known_embeddings))
    print("------------------------------------------------")


# --------------------------------------------------------
# RUN
# --------------------------------------------------------
if __name__ == "__main__":
    encode_known_faces()
