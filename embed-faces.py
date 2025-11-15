"""
==========================================================
 Face Encoder - Known People Embedding Generator
 Author      : CodeWithVignesh
 Version     : 2.0
 Description : Reads all images from the 'known' folder,
               detects faces using RetinaFace, preprocesses
               them, computes embeddings using DeepFace,
               and stores all embeddings in known_faces.pkl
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
THRESHOLD = 0.10            # Not used here but kept for future use
EMBEDDING_FILE = "known_faces.pkl"
TEMP_SIZE = (160, 160)


# --------------------------------------------------------
# UTILITIES
# --------------------------------------------------------
def preprocess_face(face):
    """Convert DeepFace face ROI to grayscale + resize."""
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, TEMP_SIZE)

    gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_embedding(face_img):
    """Compute DeepFace embedding using a temporary file."""
    temp = f"temp_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(temp, cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

    try:
        embedding = DeepFace.represent(
            temp,
            model_name=MODEL_NAME,
            detector_backend="skip"
        )[0]["embedding"]
    except Exception as e:
        print("Error computing embedding:", e)
        os.remove(temp)
        return None

    os.remove(temp)
    return np.array(embedding)


# --------------------------------------------------------
# MAIN ENCODER
# --------------------------------------------------------
def encode_known_faces():
    known_embeddings = {}
    print("\nEncoding known faces from folder:", KNOWN_FOLDER)
    print("------------------------------------------------")

    for file in os.listdir(KNOWN_FOLDER):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        name = os.path.splitext(file)[0]
        img_path = os.path.join(KNOWN_FOLDER, file)

        # Detect face
        faces = DeepFace.extract_faces(
            img_path,
            detector_backend="retinaface",
            enforce_detection=False
        )

        if len(faces) == 0:
            print(f"[SKIPPED] No face detected in: {file}")
            continue

        # Preprocess
        face_img = preprocess_face(faces[0]["face"])

        # Compute embedding
        embedding = compute_embedding(face_img)
        if embedding is None:
            print(f"[ERROR] Failed embedding for: {file}")
            continue

        known_embeddings[name] = embedding
        print(f"[OK] Encoded: {name}")

    # Save embeddings
    with open(EMBEDDING_FILE, "wb") as f:
        pickle.dump(known_embeddings, f)

    print("\n------------------------------------------------")
    print(f"Saved embeddings → {EMBEDDING_FILE}")
    print("Total encoded faces:", len(known_embeddings))
    print("------------------------------------------------")


# --------------------------------------------------------
# RUN
# --------------------------------------------------------
if __name__ == "__main__":
    encode_known_faces()
