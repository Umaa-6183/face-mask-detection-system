# 🎭 Face Mask Detection & Compliance System

A **fully-featured**, real-time face mask detection and compliance monitoring system using **YOLOv8**, **MediaPipe**, **SORT tracking**, and **face recognition** with inpainting-based face reveal.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **YOLOv8 + MediaPipe** | Multi-person face detection (static & moving) |
| **Mask Compliance %** | 0–100% score with landmark analysis |
| **Green / Red Boxes** | ≥50% → green, <50% → red |
| **SORT Tracking** | Persistent IDs across frames |
| **Beep Alarm** | Web Audio API + pygame for violations |
| **Face Recognition** | Match masked persons to database |
| **Face Reveal** | Click masked face → see identity + reconstructed face |
| **Side-by-Side** | Masked vs revealed comparison |
| **Image Upload** | Detect in uploaded JPG/PNG |
| **Video Upload** | Process MP4/AVI with full annotation |
| **SQLite Logging** | All detections, alerts, sessions |
| **CSV Export** | Download compliance log |
| **Live Dashboard** | SocketIO real-time stats |

---

## 📊 Compliance Logic

```
100% → Full mask (nose + mouth + chin covered)  → 🟢 Green
 75% → Mouth covered, nose partially exposed    → 🟢 Green
 50% → Nose only OR mouth only covered          → 🟢 Green
 25% → Chin strap / improperly worn             → 🔴 Red + ALARM
  0% → No mask at all                           → 🔴 Red + ALARM
```

**Rule:** `compliance_pct >= 50` → Green box, no alarm  
**Rule:** `compliance_pct < 50`  → Red box + beep alarm + DB alert log

---

## 🚀 Quick Start

### Option 1 – Minimal install (recommended first time)
```bash
cd face_mask_system
pip install flask flask-socketio eventlet opencv-python mediapipe ultralytics numpy Pillow scipy pandas face-recognition pygame
python run.py
```

### Option 2 – Full install script
```bash
cd face_mask_system
bash install.sh
source venv/bin/activate
python run.py
```

### Option 3 – Direct pip
```bash
pip install -r requirements.txt
python run.py
```

Open browser: **http://localhost:5000**

---

## 🗂 Project Structure

```
face_mask_system/
├── run.py                  # Entry point
├── main.py                 # Flask app + routes + streaming
├── config.py               # All settings
├── requirements.txt
├── install.sh
│
├── detector/
│   ├── face_detector.py    # YOLOv8 + MediaPipe detection
│   ├── mask_analyzer.py    # Compliance % via face mesh
│   └── tracker.py          # SORT Kalman tracker
│
├── recognition/
│   ├── face_recognizer.py  # face_recognition library + DB
│   └── face_revealer.py    # Inpainting + side-by-side reveal
│
├── audio/
│   └── sound_manager.py    # Pygame + Web Audio beep
│
├── database/
│   └── db_manager.py       # SQLite CRUD
│
├── utils/
│   └── drawing.py          # Box drawing + HUD annotation
│
├── templates/
│   ├── index.html          # Main dashboard
│   ├── logs.html           # Compliance log viewer
│   └── register.html       # Face registration
│
├── static/
│   ├── css/style.css
│   └── js/app.js
│
├── known_faces/            # Store registered face images here
├── uploads/                # Temporary uploads
├── exports/                # Annotated output files
├── logs/                   # Log files
└── database/face_mask.db   # SQLite database
```

---

## 🎯 How to Use

### Live Camera
1. Open **http://localhost:5000**
2. Camera feed starts automatically
3. Green box = masked (≥50%), Red box = violation (<50%)
4. **Click any green-boxed (masked) face** → reveals identity
5. Alarm beeps automatically when violations detected

### Upload Image/Video
1. Click **Upload File** tab
2. Drag & drop or browse for image/video
3. Results shown with annotated boxes + compliance %
4. Click a masked face in the result to reveal identity

### Register Known Faces
1. Go to **http://localhost:5000/register**
2. Upload a clear, unmasked face photo with the person's name
3. System will recognize them in future detections

### View Logs
1. Go to **http://localhost:5000/logs**
2. See all detection events, alerts, compliance stats
3. Download CSV report

---

## ⚙ Configuration (`config.py`)

```python
CAMERA_INDEX = 0          # 0 = default webcam
ALERT_THRESHOLD = 50      # % below which alarm triggers
PROCESS_EVERY_N_FRAMES = 2  # Skip frames for performance
FACE_RECOGNITION_TOLERANCE = 0.55  # Lower = stricter matching
```

---

## 🧠 Face Reveal Technology

When you click a masked face:

1. **Database lookup** – Uses upper face (eyes/forehead) to match against registered persons
2. **If known** → Shows stored clear photo side-by-side
3. **If unknown** → OpenCV TELEA inpainting reconstructs lower face from:
   - Skin-tone analysis of forehead region
   - Texture synthesis from visible face regions
   - Color transfer for natural blending
4. **Side-by-side display** shows masked vs. revealed

For best results, register persons beforehand using their clear face photo.

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not opening | Check `CAMERA_INDEX` in config.py (try 0, 1, 2) |
| face_recognition fails | Install cmake + dlib: `pip install cmake dlib face-recognition` |
| No sound | Browser requires user interaction first; click anywhere |
| Slow detection | Set `PROCESS_EVERY_N_FRAMES = 3` or 4 |
| No faces detected | Ensure good lighting; lower `CONFIDENCE_THRESHOLD` |

---

## 📦 Dependencies

**Core:** Flask, OpenCV, MediaPipe, NumPy, Pillow  
**Detection:** Ultralytics (YOLOv8)  
**Tracking:** SciPy (Kalman/Hungarian)  
**Recognition:** face_recognition, DeepFace  
**Sound:** pygame  
**Database:** SQLite3 (built-in)  
**Web:** Flask-SocketIO, EventLet  

