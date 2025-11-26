"""
==========================================================
 Face Recognition - Group Photo Matching
 Author      : CodeWithVignesh
 Version     : 3.0
 Description : DeepFace group recognition with output folder,
               CSV export of seen/missing, and auto-timestamped logs.
==========================================================
"""

import os
import cv2
import uuid
import pickle
import csv
import numpy as np
from datetime import datetime
from deepface import DeepFace

# --------------------------------------------------------
# CONFIG
# --------------------------------------------------------
MODEL_NAME = "VGG-Face"
THRESHOLD = 0.35            # Cosine similarity threshold
TEMP_SIZE = (160, 160)
KNOWN_PICKLE = "known_faces.pkl"
GROUP_IMAGE_PATH = "group.jpg"
OUTPUT_FOLDER = "output"
CSV_FOLDER = "output/reports"

# Create folders if missing
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CSV_FOLDER, exist_ok=True)


# --------------------------------------------------------
# UTILITIES
# --------------------------------------------------------
def load_known_embeddings(path):
    """Load stored embeddings."""
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize_bbox(fa, img_w, img_h):
    x = int(round(float(fa.get("x", 0))))
    y = int(round(float(fa.get("y", 0))))
    w = int(round(float(fa.get("w", img_w))))
    h = int(round(float(fa.get("h", img_h))))

    x = max(0, x)
    y = max(0, y)
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    return x, y, w, h


def preprocess_face(face):
    """Preprocess DeepFace ROI."""
    face = (face * 255).astype("uint8")
    face = cv2.resize(face, TEMP_SIZE)
    gray = cv2.equalizeHist(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def compute_embedding(face_img):
    """Compute DeepFace embedding."""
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
    return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))


# --------------------------------------------------------
# RECOGNITION
# --------------------------------------------------------
def recognize_faces(group_img, known_embeddings):
    print("\nDetecting faces...")
    faces = DeepFace.extract_faces(group_img, detector_backend="retinaface")
    print("Faces detected:", len(faces))

    img = cv2.imread(group_img)
    img_h, img_w = img.shape[:2]

    best_match = {}
    used_boxes = []
    seen = set()

    for data in faces:
        x, y, w, h = normalize_bbox(data.get("facial_area", {}), img_w, img_h)
        face_img = preprocess_face(data["face"])
        emb = compute_embedding(face_img)

        best_person = None
        best_score = -1

        for name, known_emb in known_embeddings.items():
            dist = cosine_similarity(emb, known_emb)

            if dist < THRESHOLD:
                continue

            if dist > best_score:
                best_score = dist
                best_person = name

        if best_person is None:
            continue

        base_person = best_person.split("-")[0].strip().lower()

        if base_person in seen:
            continue

        if any(abs(x - bx) < 10 and abs(y - by) < 10 for (bx, by, bw, bh) in used_boxes):
            continue

        # Store matched box
        best_match[base_person] = {"score": best_score, "box": (x, y, w, h)}
        used_boxes.append((x, y, w, h))

    # ----------------------------
    # draw boxes
    # ----------------------------
    for name, info in best_match.items():
        x, y, w, h = info["box"]
        if w < 20 or h < 20:
            continue
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
        seen.add(name)

    return img, seen


# --------------------------------------------------------
# CSV EXPORT
# --------------------------------------------------------
def is_date_format(s):
    """Check if filename looks like a date."""
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except:
        return False


def create_csv_report(group_file, seen, missing):
    """Generate CSV file."""

    # Extract base file name
    base = os.path.splitext(os.path.basename(group_file))[0]

    # If file name is not a valid date, replace with timestamp
    if not is_date_format(base):
        base = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    csv_path = os.path.join(CSV_FOLDER, f"{base}.csv")

    # Write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_image", "seen", "missing"])
        writer.writerow([
            os.path.basename(group_file),
            ", ".join(seen) if seen else "None",
            ", ".join(missing) if missing else "None"
        ])

    return csv_path


# --------------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------------
if __name__ == "__main__":

    # Load group image path
    input_path = input("Enter group image path (default: group.jpg): ").strip()
    if input_path:
        GROUP_IMAGE_PATH = input_path

    # Adjust threshold based on image
    if GROUP_IMAGE_PATH == "group.jpg":
        THRESHOLD = 0.30
    elif GROUP_IMAGE_PATH == "group-1.jpg":
        THRESHOLD = 0.35
    
    
    print("\nLoading known embeddings...")
    known_embeddings = load_known_embeddings(KNOWN_PICKLE)
    print("Loaded:", list(known_embeddings.keys()))

    labeled_img, seen = recognize_faces(GROUP_IMAGE_PATH, known_embeddings)
    missing = set(known_embeddings.keys()) - seen

    # Save labeled output image
    output_image_path = os.path.join(
        OUTPUT_FOLDER,
        os.path.basename(GROUP_IMAGE_PATH).replace(".jpg", "_labeled.jpg")
    )
    cv2.imwrite(output_image_path, labeled_img)

    # Create CSV file
    csv_path = create_csv_report(GROUP_IMAGE_PATH, seen, missing)

    # Console summary
    print("\n-----------------------------")
    print("Seen   :", list(seen))
    print("Missing:", list(missing))
    print("-----------------------------")

    print(f"\nSaved labeled image in: {output_image_path}")
    print(f"Saved CSV report in   : {csv_path}")
