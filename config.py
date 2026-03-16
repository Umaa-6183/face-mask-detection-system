"""
Configuration for Face Mask Detection System
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Paths ───────────────────────────────────────────────────────────────────
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
DB_PATH = os.path.join(BASE_DIR, "database", "face_mask.db")

# ─── Detection Settings ───────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.45
NMS_THRESHOLD = 0.4
FACE_MIN_SIZE = 30          # minimum face size in pixels
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
PROCESS_EVERY_N_FRAMES = 2  # process every N frames for performance

# ─── Mask Compliance Thresholds ──────────────────────────────────────────────
MASK_COMPLIANT_THRESHOLD = 50     # >= 50% → green box
MASK_FULL_THRESHOLD = 90          # >= 90% → fully compliant

# Compliance levels
# 100%  = full mask (nose + mouth + chin covered)
# 75%   = mouth covered, nose NOT fully covered
# 50%   = mouth only OR nose only
# 25%   = chin strap / worn improperly
# 0%    = no mask at all

# ─── Alert / Sound Settings ──────────────────────────────────────────────────
ALERT_BEEP_INTERVAL = 2.0   # seconds between beeps
ALERT_THRESHOLD = 50         # beep when compliance < this %

# ─── Tracking Settings ────────────────────────────────────────────────────────
MAX_DISAPPEARED = 30         # frames before track is removed
MAX_DISTANCE = 100           # max pixel distance for track association
IOU_THRESHOLD = 0.3

# ─── Face Recognition Settings ───────────────────────────────────────────────
FACE_RECOGNITION_TOLERANCE = 0.55
FACE_RECOGNITION_MODEL = "hog"   # "hog" (fast) or "cnn" (accurate)
EMBEDDING_MATCH_THRESHOLD = 0.50  # lowered: registered full-face vs masked-face has lower similarity

# ─── Web Server Settings ──────────────────────────────────────────────────────
HOST = "0.0.0.0"
PORT = 5000
DEBUG = False
SECRET_KEY = "face_mask_system_2024"
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB

# ─── Camera Settings ─────────────────────────────────────────────────────────
CAMERA_INDEX = 0
CAMERA_FPS = 30

# ─── YOLOv8 Model ────────────────────────────────────────────────────────────
# Primary mask detection model (keremberke fine-tuned on face mask dataset)
YOLO_MASK_MODEL = "keremberke/yolov8n-face-mask-detection"
YOLO_PERSON_MODEL = "yolov8n.pt"

# ─── Colors (BGR for OpenCV) ─────────────────────────────────────────────────
COLOR_GREEN = (0, 200, 0)
COLOR_RED = (0, 0, 220)
COLOR_YELLOW = (0, 200, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_BLUE = (220, 100, 0)
COLOR_ORANGE = (0, 140, 255)

# ─── Box Styles ──────────────────────────────────────────────────────────────
BOX_THICKNESS = 2
LABEL_FONT_SCALE = 0.55
LABEL_THICKNESS = 2

# Ensure directories exist
for d in [KNOWN_FACES_DIR, UPLOADS_DIR, MODELS_DIR, LOGS_DIR, EXPORTS_DIR,
          os.path.dirname(DB_PATH)]:
    os.makedirs(d, exist_ok=True)

# ── AI API Keys (set as environment variable for face reveal) ────────────────
import os as _os
ANTHROPIC_API_KEY = _os.environ.get("ANTHROPIC_API_KEY", "")
