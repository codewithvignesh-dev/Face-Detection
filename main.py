"""
==========================================================
 Face Recognition - Group Photo Matching
 Author      : CodeWithVignesh
 Version     : 2.0
 Description : Optimized DeepFace group recognition system
               with best-face-per-person matching.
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
THRESHOLD = 0.10
TEMP_SIZE = (160, 160)
KNOWN_PICKLE = "known_faces.pkl"
GROUP_IMAGE_PATH = "group.jpg"


# --------------------------------------------------------
# UTILITIES
# --------------------------------------------------------
def load_known_embeddings(path):
    """Load stored face embeddings."""
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize_bbox(fa, img_w, img_h):
    """Normalize bounding box values from DeepFace output."""
    x = int(round(float(fa.get("x", 0))))
    y = int(round(float(fa.get("y", 0))))
    w = int(round(float(fa.get("w", img_w))))
    h = int(round(float(fa.get("h", img_h))))

    # Clamp values
    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)

    return x, y, w, h


def preprocess_face(face):
    """Convert DeepFace face ROI to model-ready grayscale 160x160."""
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, TEMP_SIZE)

    gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_embedding(face_img):
    """Save temporary file, compute embedding, delete file."""
    temp = f"temp_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(temp, cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

    embedding = DeepFace.represent(
        temp,
        model_name=MODEL_NAME,
        detector_backend="skip"
    )[0]["embedding"]

    os.remove(temp)
    return np.array(embedding)


def cosine_similarity(e1, e2):
    """Cosine similarity between two embeddings."""
    return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))


# --------------------------------------------------------
# MAIN RECOGNITION FUNCTION
# --------------------------------------------------------
def recognize_faces(group_img, known_embeddings):
    """Detect faces, compute embeddings, match to known persons."""

    print("\nDetecting faces...")
    faces = DeepFace.extract_faces(group_img, detector_backend="retinaface")

    print("Faces detected:", len(faces))
    img = cv2.imread(group_img)
    img_h, img_w = img.shape[:2]

    best_match = {}
    seen = set()

    for data in faces:
        x, y, w, h = normalize_bbox(data.get("facial_area", {}), img_w, img_h)
        face_img = preprocess_face(data["face"])
        emb = compute_embedding(face_img)

        for name, known_emb in known_embeddings.items():
            dist = cosine_similarity(emb, known_emb)

            if dist < THRESHOLD:
                continue

            if name not in best_match or dist > best_match[name]["score"]:
                best_match[name] = {"score": dist, "box": (x, y, w, h)}

    # Draw detections
    for name, info in best_match.items():
        x, y, w, h = info["box"]
        score = info["score"]
        seen.add(name)

        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(img, f"{name} ({score:.3f})",
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

    return img, seen


# --------------------------------------------------------
# EXECUTION
# --------------------------------------------------------
if __name__ == "__main__":
    print("\nLoading known embeddings...")
    known_embeddings = load_known_embeddings(KNOWN_PICKLE)
    print("Loaded:", list(known_embeddings.keys()))
    labeled_img, seen = recognize_faces(GROUP_IMAGE_PATH, known_embeddings)
    missing = set(known_embeddings.keys()) - seen
    print("\n-----------------------------")
    print("Seen   :", list(seen))
    print("Missing:", list(missing))
    print("-----------------------------")
    output_path = GROUP_IMAGE_PATH.replace(".jpg", "_labeled.jpg")
    cv2.imwrite(output_path, labeled_img)
    print(f"\nSaved labeled image as: {output_path}")
