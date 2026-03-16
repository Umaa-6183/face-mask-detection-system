#!/usr/bin/env bash
# =============================================================
#  Face Mask Detection System – Setup Script
# =============================================================
set -e

BOLD="\033[1m"
GREEN="\033[32m"
YELLOW="\033[33m"
RED="\033[31m"
RESET="\033[0m"

log()   { echo -e "${GREEN}[SETUP]${RESET} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${RESET}  $1"; }
error() { echo -e "${RED}[ERROR]${RESET} $1"; exit 1; }

echo -e "\n${BOLD}============================================================"
echo "  Face Mask Detection System – Automated Setup"
echo -e "============================================================${RESET}\n"

# ── Check Python ──────────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
    error "Python 3 not found. Please install Python 3.9+"
fi

PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log "Python $PY_VER detected"

# ── Virtual Environment ───────────────────────────────────────────────────────
if [ ! -d "venv" ]; then
    log "Creating virtual environment…"
    python3 -m venv venv
fi

log "Activating virtual environment…"
source venv/bin/activate

# ── Upgrade pip ──────────────────────────────────────────────────────────────
log "Upgrading pip…"
pip install --upgrade pip -q

# ── Core dependencies ─────────────────────────────────────────────────────────
log "Installing core dependencies (this may take a few minutes)…"

pip install -q \
    flask flask-socketio eventlet \
    opencv-python numpy Pillow scipy pandas \
    ultralytics \
    mediapipe \
    pygame

log "Core dependencies installed ✓"

# ── Face recognition ─────────────────────────────────────────────────────────
log "Installing face recognition libraries…"
pip install -q dlib || warn "dlib failed – trying cmake first"
pip install -q face-recognition || warn "face-recognition failed – recognition disabled"
pip install -q deepface || warn "deepface install failed – basic recognition only"

# ── Tracking & ML ────────────────────────────────────────────────────────────
log "Installing tracking and ML libraries…"
pip install -q filterpy scikit-learn imutils

log "All dependencies installed ✓"

# ── Create required directories ───────────────────────────────────────────────
log "Creating directories…"
mkdir -p known_faces uploads models logs exports database static/{css,js} templates

# ── Download YOLOv8 weights (nano) ────────────────────────────────────────────
log "Pre-fetching YOLOv8n weights…"
python3 -c "
try:
    from ultralytics import YOLO
    YOLO('yolov8n.pt')
    print('YOLOv8n weights ready')
except Exception as e:
    print(f'Note: weights will download on first run ({e})')
"

echo -e "\n${BOLD}${GREEN}============================================================"
echo "  Setup complete!"
echo "  Run the application with:"
echo "    source venv/bin/activate"
echo "    python main.py"
echo "  Then open: http://localhost:5000"
echo -e "============================================================${RESET}\n"
