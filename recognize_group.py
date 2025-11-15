import os
import cv2
import uuid
import pickle
import numpy as np
from deepface import DeepFace

MODEL_NAME = "VGG-Face"
THRESHOLD = 0.10

with open("known_faces.pkl", "rb") as f:
    known_embeddings = pickle.load(f)

print("Loaded:", list(known_embeddings.keys()))

group_path = "group.jpg"
faces = DeepFace.extract_faces(group_path, detector_backend="retinaface")

print("Detected faces:", len(faces))

image = cv2.imread(group_path)
h_img, w_img = image.shape[:2]
seen = set()

def normalize_bbox(fa, img_w, img_h):
    x = fa.get("x")
    y = fa.get("y")
    w = fa.get("w")
    h = fa.get("h")
    if x is None or y is None or w is None or h is None:
        return 0, 0, img_w, img_h
    try:
        x_f = float(x)
        y_f = float(y)
        w_f = float(w)
        h_f = float(h)
    except Exception:
        x_f, y_f, w_f, h_f = x, y, w, h
    if (w_f > img_w) or (h_f > img_h) or (x_f + w_f > img_w) or (y_f + h_f > img_h):
        x2 = int(round(w_f))
        y2 = int(round(h_f))
        x = int(round(x_f))
        y = int(round(y_f))
        w = x2 - x
        h = y2 - y
    else:
        x = int(round(x_f))
        y = int(round(y_f))
        w = int(round(w_f))
        h = int(round(h_f))
    if x < 0:
        x = 0
    if y < 0:
        y = 0
    if x + w > img_w:
        w = img_w - x
    if y + h > img_h:
        h = img_h - y
    if w < 1:
        w = 1
    if h < 1:
        h = 1
    return x, y, w, h

best_match_name = None
best_match_score = -999
best_match_box = None

for data in faces:
    fa = data.get("facial_area", {})
    x, y, w, h = normalize_bbox(fa, w_img, h_img)
    face = data["face"]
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
    emb = np.array(embedding)
    matched_name = None
    for name, known_emb in known_embeddings.items():
        dist = np.dot(emb, known_emb) / (np.linalg.norm(emb) * np.linalg.norm(known_emb))
        if dist > THRESHOLD:
            print(f"[MATCH] {name} (distance: {dist:.4f})")
            if dist > best_match_score:
                best_match_score = dist
                best_match_name = name
                best_match_box = (x, y, w, h)
                seen.add(name)
                matched_name = name
print("\n---------------------")
print("Best Match:", best_match_name)
print("Score:", best_match_score)
print("---------------------")
if best_match_name and best_match_box:
    x, y, w, h = best_match_box
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(
        image,
        f"{best_match_name} ({best_match_score:.3f})",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )
missing = set(known_embeddings.keys()) - seen
print("\n---------------------")
print("Seen:", list(seen))
print("Missing:", list(missing))
print("---------------------")
cv2.imwrite("output.jpg", image)
print("Saved labeled image as output.jpg")
