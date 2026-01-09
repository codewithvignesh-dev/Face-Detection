import os
import cv2
import uuid
import pickle
import csv
import base64
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify
from deepface import DeepFace

# ---------------- CONFIG ----------------
MODEL_NAME = "VGG-Face"
THRESHOLD = 0.35
TEMP_SIZE = (160, 160)
KNOWN_PICKLE = "known_faces.pkl"
OUTPUT_FOLDER = "static/output"
CSV_FOLDER = "static/reports"
UPLOAD_FOLDER = "uploads"
session = {}
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CSV_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- CORE LOGIC (FROM YOUR SCRIPTS) ----------------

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
    results = {}
    seen = set()

    for data in faces:
        x, y, w, h = map(int, [
            data["facial_area"]["x"],
            data["facial_area"]["y"],
            data["facial_area"]["w"],
            data["facial_area"]["h"],
        ])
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

    return csv_filename

# ---------------- ROUTES ----------------

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            return redirect(request.url)

        file = request.files["image"]
        if file.filename == "":
            return redirect(request.url)

        filename = f"{uuid.uuid4().hex}_{file.filename}"
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(image_path)

        known_embeddings = load_known_embeddings()
        labeled_img, seen = recognize_faces(image_path, known_embeddings)
        missing = set(known_embeddings.keys()) - seen

        output_img_name = f"{os.path.splitext(filename)[0]}-labeled.jpg"
        output_img_path = os.path.join(OUTPUT_FOLDER, output_img_name)
        cv2.imwrite(output_img_path, labeled_img)

        csv_file = create_csv_report(image_path, seen, missing)

        return render_template(
            "result.html",
            image_file=output_img_name,
            seen=seen,
            missing=missing,
            csv_file=csv_file,
        )

    return render_template("index.html")


@app.route("/output/<filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route("/reports/<filename>")
def report_file(filename):
    return send_from_directory(CSV_FOLDER, filename)


@app.route("/capture", methods=["POST"])
def capture():
    data = request.json["image"]
    header, encoded = data.split(",", 1)
    image_data = base64.b64decode(encoded)

    filename = f"{uuid.uuid4().hex}.jpg"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    with open(image_path, "wb") as f:
        f.write(image_data)

    known_embeddings = load_known_embeddings()
    labeled_img, seen = recognize_faces(image_path, known_embeddings)
    missing = set(known_embeddings.keys()) - seen

    output_img_name = f"{os.path.splitext(filename)[0]}-labeled.jpg"
    output_img_path = os.path.join(OUTPUT_FOLDER, output_img_name)
    cv2.imwrite(output_img_path, labeled_img)

    csv_file = create_csv_report(image_path, seen, missing)
    session['seen'] = seen
    session['missing'] = missing
    session['csv_file'] = csv_file
    return jsonify({"filename": output_img_name})


@app.route("/result/<filename>")
def show_result(filename):
    seen = session.get('seen', set())
    missing = session.get('missing', set())
    csv_file = session.get('csv_file', '')
    return render_template("result.html", image_file=filename, seen=seen, missing=missing, csv_file=csv_file)


if __name__ == "__main__":
    app.run(debug=True)
