"""
Model Downloader for Face Mask Detection System
Run once before starting: python models/download_models.py
"""
import os
import sys
import urllib.request
import shutil
import zipfile
from pathlib import Path

BASE = Path(__file__).parent          # .../face_mask_system/models/
status = {}

# ── ANSI helpers ──────────────────────────────────────────────────────────────
OK = "\033[92m✓\033[0m"
ERR = "\033[91m✗\033[0m"
INF = "\033[94mℹ\033[0m"
WRN = "\033[93m!\033[0m"


def progress(count, block, total):
    done = count * block
    if total > 0:
        pct = min(100, done * 100 // total)
        mb = done / 1024 / 1024
        tot = total / 1024 / 1024
        print(f"\r    {pct:3d}%  {mb:.1f}/{tot:.1f} MB", end="", flush=True)


def dl(url, dest, label):
    dest = Path(dest)
    if dest.exists():
        print(f"  {OK} {label} – already exists")
        return True
    print(f"  {INF} Downloading {label}…")
    try:
        urllib.request.urlretrieve(url, dest, progress)
        print(f"\n  {OK} {label} ({dest.stat().st_size/1024/1024:.1f} MB)")
        return True
    except Exception as e:
        print(f"\n  {ERR} {label}: {e}")
        if dest.exists():
            dest.unlink()
        return False


print("=" * 62)
print("  Face Mask AI – Model Downloader")
print("=" * 62)

# ─────────────────────────────────────────────────────────────────────────────
# 1. MediaPipe BlazeFace TFLite  (Face Detection, 0.8 MB)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/5] MediaPipe BlazeFace  (Face Detection)")
ok = dl(
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    BASE / "blaze_face_short_range.tflite",
    "BlazeFace TFLite"
)
status["BlazeFace TFLite"] = ok

# ─────────────────────────────────────────────────────────────────────────────
# 2. MediaPipe FaceLandmarker  (Face Landmarks, 11.6 MB)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/5] MediaPipe FaceLandmarker  (468 Face Landmarks)")
ok = dl(
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task",
    BASE / "face_landmarker.task",
    "FaceLandmarker"
)
status["FaceLandmarker"] = ok

# ─────────────────────────────────────────────────────────────────────────────
# 3. YOLOv8n Face-Mask  (Mask Detection, ~6 MB)
#    Tries 4 sources in order; uses first that works
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/5] YOLOv8n Face-Mask  (Mask Detection, 3 classes)")
dest_yolo = BASE / "yolov8n_face_mask.pt"
yolo_ok = False

if dest_yolo.exists():
    print(f"  {OK} YOLOv8n-face-mask – already exists")
    yolo_ok = True

# Source A: keremberke GitHub direct release (no auth)
if not yolo_ok:
    yolo_ok = dl(
        "https://github.com/keremberke/awesome-yolov8-models/releases/"
        "download/v1.0.0/yolov8n-face-mask-detection.pt",
        dest_yolo, "YOLOv8n-face-mask (GitHub release)"
    )

# Source B: HuggingFace correct filename (not best.pt)
if not yolo_ok:
    yolo_ok = dl(
        "https://huggingface.co/keremberke/yolov8n-face-mask-detection/"
        "resolve/main/yolov8n-face-mask-detection.pt",
        dest_yolo, "YOLOv8n-face-mask (HuggingFace)"
    )

# Source C: ultralytics hub API (downloads internally then we copy)
if not yolo_ok:
    print(f"  {INF} Trying ultralytics hub…")
    try:
        from ultralytics import YOLO
        model = YOLO("keremberke/yolov8n-face-mask-detection")
        # Find where ultralytics cached it
        import glob
        cached = glob.glob(os.path.expanduser(
            "~/.config/Ultralytics/**/*face*mask*.pt"), recursive=True)
        if cached:
            shutil.copy2(cached[0], dest_yolo)
            print(f"  {OK} YOLOv8n-face-mask (ultralytics hub)")
            yolo_ok = True
        else:
            model.save(str(dest_yolo))
            yolo_ok = dest_yolo.exists()
            if yolo_ok:
                print(f"  {OK} YOLOv8n-face-mask saved")
    except Exception as e:
        print(f"  {WRN} ultralytics hub: {e}")

# Source D: HuggingFace hub with hf_hub_download
if not yolo_ok:
    print(f"  {INF} Trying huggingface_hub…")
    try:
        from huggingface_hub import hf_hub_download
        # Try both known filenames
        for fname in ["yolov8n-face-mask-detection.pt", "best.pt", "model.pt"]:
            try:
                path = hf_hub_download(
                    repo_id="keremberke/yolov8n-face-mask-detection",
                    filename=fname,
                    local_dir=str(BASE)
                )
                shutil.move(str(path), str(dest_yolo))
                print(f"  {OK} YOLOv8n-face-mask via hf_hub ({fname})")
                yolo_ok = True
                break
            except Exception:
                continue
    except ImportError:
        pass
    except Exception as e:
        print(f"  {WRN} hf_hub: {e}")

if not yolo_ok:
    print(f"  {ERR} YOLOv8n-face-mask: all sources failed")
    print(f"  {INF} The system will use skin-blob detection instead (still works)")
    print(f"  {INF} To download manually:")
    print(f"       1. Visit: https://github.com/keremberke/awesome-yolov8-models/releases")
    print(f"       2. Download: yolov8n-face-mask-detection.pt")
    print(f"       3. Save to: {dest_yolo}")

status["YOLOv8n-face-mask"] = yolo_ok

# ─────────────────────────────────────────────────────────────────────────────
# 4. InsightFace ArcFace buffalo_l  (Face Recognition, ~326 MB)
#    FIX: root=BASE.parent so files land in BASE/buffalo_l (not BASE/models/buffalo_l)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/5] InsightFace ArcFace buffalo_l  (Face Recognition, 99.8% accuracy)")
# ── Check BOTH possible paths (handles previously-downloaded wrong-path case) ─
buffalo_correct = BASE / "buffalo_l"
buffalo_wrong = BASE / "models" / "buffalo_l"

# If downloaded to wrong path, move it
if buffalo_wrong.exists() and not buffalo_correct.exists():
    print(f"  {INF} Moving buffalo_l to correct path…")
    shutil.move(str(buffalo_wrong), str(buffalo_correct))
    print(f"  {OK} Moved to {buffalo_correct}")

if buffalo_correct.exists() and any(buffalo_correct.iterdir()):
    total = sum(f.stat().st_size for f in buffalo_correct.rglob(
        "*") if f.is_file())
    print(f"  {OK} buffalo_l – already at correct path ({total/1024/1024:.1f} MB)")
    status["InsightFace buffalo_l"] = True
else:
    try:
        import insightface
        from insightface.app import FaceAnalysis
        print(f"  {INF} Downloading buffalo_l (~326 MB) from insightface GitHub…")
        # root=BASE.parent → insightface creates BASE.parent/models/buffalo_l = BASE/buffalo_l ✓
        app = FaceAnalysis(
            name="buffalo_l",
            root=str(BASE.parent),   # FIX: was str(BASE)
            providers=["CPUExecutionProvider"]
        )
        app.prepare(ctx_id=0, det_size=(320, 320))
        if buffalo_correct.exists():
            total = sum(f.stat().st_size for f in buffalo_correct.rglob(
                "*") if f.is_file())
            print(f"  {OK} buffalo_l downloaded ({total/1024/1024:.1f} MB)")
            status["InsightFace buffalo_l"] = True
        else:
            print(f"  {WRN} Downloaded but not found at expected path")
            status["InsightFace buffalo_l"] = False
    except ImportError:
        print(f"  {ERR} insightface not installed")
        print(f"       Run: pip install insightface onnxruntime")
        status["InsightFace buffalo_l"] = False
    except Exception as e:
        print(f"  {ERR} buffalo_l: {e}")
        status["InsightFace buffalo_l"] = False

# ─────────────────────────────────────────────────────────────────────────────
# 5. LaMa Inpainting  (Face Reveal, ~200 MB)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/5] LaMa Inpainting  (Face Reveal quality)")
lama_dir = BASE / "big-lama"
if lama_dir.exists() and any(lama_dir.rglob("*.pt")) or \
   lama_dir.exists() and any(lama_dir.rglob("*.ckpt")):
    total = sum(f.stat().st_size for f in lama_dir.rglob("*") if f.is_file())
    print(f"  {OK} LaMa – already exists ({total/1024/1024:.1f} MB)")
    status["LaMa inpainting"] = True
else:
    try:
        from huggingface_hub import snapshot_download
        print(f"  {INF} Downloading LaMa (~200 MB)…")
        snapshot_download(repo_id="smartywu/big-lama", local_dir=str(lama_dir))
        print(f"  {OK} LaMa downloaded")
        status["LaMa inpainting"] = True
    except ImportError:
        print(f"  {INF} huggingface_hub not installed – LaMa skipped")
        print(f"       Face reveal will use OpenCV inpainting fallback")
        status["LaMa inpainting"] = False
    except Exception as e:
        print(f"  {ERR} LaMa: {e}")
        status["LaMa inpainting"] = False

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 62)
print("  Download Summary")
print("=" * 62)

descriptions = {
    "BlazeFace TFLite":      "Face Detection    (required)",
    "FaceLandmarker":        "Face Landmarks    (required)",
    "YOLOv8n-face-mask":     "Mask Detection    (strongly recommended)",
    "InsightFace buffalo_l": "Face Recognition  (required for identify)",
    "LaMa inpainting":       "Face Reveal       (optional, improves quality)",
}

all_required = True
for key, desc in descriptions.items():
    ok = status.get(key, False)
    sym = OK if ok else ERR
    req = "required" in desc
    if not ok and req:
        all_required = False
    print(f"  {sym}  {key:<26} {desc}")

print()
if all_required:
    print(f"  {OK} All required models ready.  Run: python run.py")
else:
    print(f"  {WRN} Some required models missing.  See errors above.")
    print(f"  The app will still run using fallback methods.")
    print(f"  Run: python run.py")
print("=" * 62)
