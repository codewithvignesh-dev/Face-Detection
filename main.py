import os
import cv2
import uuid
import pickle
import csv
import numpy as np
from datetime import datetime
from deepface import DeepFace

MODEL_NAME = "VGG-Face"
THRESHOLD = 0.35
TEMP_SIZE = (160, 160)
KNOWN_PICKLE = "known_faces.pkl"
OUTPUT_FOLDER = "output"
CSV_FOLDER = "output/reports"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CSV_FOLDER, exist_ok=True)


def load_known_embeddings():
    with open(KNOWN_PICKLE, "rb") as f:
        return pickle.load(f)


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


def cosine_similarity(e1, e2):
    return np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))


def compute_dynamic_threshold(face_data, face_img):
    score = face_data.get("confidence", 0.75)
    w = face_data["facial_area"]["w"]
    h = face_data["facial_area"]["h"]
    size = w * h
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    thr = THRESHOLD
    if score > 0.90 and size > 20000:
        thr = 0.30
    elif score > 0.75:
        thr = 0.34
    else:
        thr = 0.39
    if sharpness < 70:
        thr = max(thr, 0.42)
    return thr


def recognize_faces(image_path, known_embeddings):
    img = cv2.imread(image_path)
    faces = DeepFace.extract_faces(image_path, detector_backend="retinaface")
    print(f"Detected Faces: {len(faces)}")
    results = {}
    seen = set()
    for data in faces:
        x, y, w, h = map(int, [data["facial_area"]["x"], data["facial_area"]["y"], data["facial_area"]["w"], data["facial_area"]["h"]])
        face_img = preprocess_face(data["face"])
        emb = compute_embedding(face_img)
        if emb is None: 
            continue
        best_name = None
        best_score = -1
        for name, person_embs in known_embeddings.items():
            for known_emb in person_embs:
                score = cosine_similarity(emb, known_emb)
                if score > best_score:
                    best_score = score
                    best_name = name
        local_threshold = compute_dynamic_threshold(data, face_img)
        print(f"Best Match = {best_name} with Threshold: {local_threshold:.4f}")
        if best_score < local_threshold:
            continue
        results[best_name] = (x, y, w, h)
        seen.add(best_name)
    for name, (x, y, w, h) in results.items():
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img, seen


def create_csv_report(img_file, seen, missing):
    base = os.path.splitext(os.path.basename(img_file))[0]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    csv_filename = f"{base}_{timestamp}.csv"
    csv_path = os.path.join(CSV_FOLDER, csv_filename)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "Seen", "Missing"])
        writer.writerow([base, ", ".join(seen), ", ".join(missing)])
    return csv_path


if __name__ == "__main__":
    image_path = input("Enter group image path: ").strip()
    if not image_path:
        image_path = "group.jpg"
    print("\nLoading known embeddings...")
    known_embeddings = load_known_embeddings()
    print("Persons:", list(known_embeddings.keys()))
    labeled_img, seen = recognize_faces(image_path, known_embeddings)
    missing = set(known_embeddings.keys()) - seen
    output_img = os.path.join(OUTPUT_FOLDER, f"{os.path.splitext(os.path.basename(image_path))[0]}-labeled.jpg")
    cv2.imwrite(output_img, labeled_img)
    csv_file = create_csv_report(image_path, seen, missing)
    print("\n✔ Recognition Done")
    print("Seen:", seen)
    print("Missing:", missing)
    print("Saved:", output_img)
    print("Report:", csv_file)
