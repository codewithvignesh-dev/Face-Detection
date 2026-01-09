# 🔍 Face Recognition Web App (Flask + DeepFace)

A professional web-based face recognition system built with **Flask**, **DeepFace**, and **OpenCV**.  
Supports **image upload** and **webcam capture** to detect, recognize, and generate reports of known individuals in group photos.

---

## 🚀 Features

- 📁 Upload group images
- 📷 Capture photos directly from webcam
- 🤖 Face recognition using **VGG-Face** model
- 🎯 Dynamic confidence thresholding
- 🖼️ Auto-labeled output images
- 📄 CSV reports with **Seen / Missing** persons
- 💎 Clean, responsive UI using **Bootstrap 5**
- 🔐 Private & proprietary license

---

## 🧠 Technology Stack

| Component | Technology |
|---------|------------|
Backend | Python, Flask |
AI / ML | DeepFace (VGG-Face) |
Computer Vision | OpenCV |
Frontend | HTML, Bootstrap 5, JavaScript |
Storage | Pickle (face embeddings) |

---

## 📂 Project Structure

project/  
│  
├── app.py  
├── embed-faces.py  
├── known_faces.pkl  
├── uploads/  
├── static/  
│   ├── output/  
│   └── reports/  
└── templates/  
    ├── base.html  
    ├── index.html  
    └── result.html  


---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/codewithvignesh-dev/Face-Detection.git
cd Face-Detection
```

### 2️⃣ Install Dependencies
```bash
pip install flask deepface opencv-python numpy
```

> Make sure Python 3.8+ is installed.

---

### 🧩 Preparing Known Faces

Create a folder named known/:

known/  
├── Person1/  
│   ├── img1.jpg  
│   └── img2.jpg  
├── Person2/  
│   └── img1.jpg  

Then run:

```bash
python embed-faces.py
```

> ✔ This generates: known_faces.pkl

---

### ▶️ Running the Application

```bash
python app.py
```

Open in your browser:

```bash
http://127.0.0.1:5000
```

---
### 📷 Usage
🔹 Upload Mode

- Select a group photo.

- Click Start Recognition.

- View labeled image and download CSV report.

🔹 Webcam Mode

- Open Webcam Capture tab.

- Click Start Camera.

- Capture a photo.

- Recognition runs automatically.

---

## 📄 Output
### 🖼️ Labeled Image

Saved in:
```bash
static/output/
```

### 📊 CSV Report

Saved in:
```bash
static/reports/
```

### Format:
```bash
image,Seen,Missing
group1,person1 person2,person3
```

---

## 🔐 Security & Privacy

All data is processed locally.

No images or biometric data are uploaded to any third-party server.

Designed for private, controlled environments only.
