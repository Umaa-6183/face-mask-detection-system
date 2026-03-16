#!/bin/bash
# Face Mask Detection System – Installer
set -e
echo "============================================================"
echo "  Face Mask Detection System – Installation"
echo "============================================================"

# Create virtual environment
if [ ! -d "venv" ]; then
  echo "[1/5] Creating virtual environment..."
  python3 -m venv venv
fi
source venv/bin/activate

# Upgrade pip
echo "[2/5] Upgrading pip..."
pip install --upgrade pip -q

# Install PyTorch (CPU by default – GPU users uncomment the commented line)
echo "[3/5] Installing PyTorch (CPU)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
# For CUDA 11.8: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install core deps
echo "[4/5] Installing core dependencies..."
pip install flask flask-socketio eventlet -q
pip install opencv-python mediapipe ultralytics -q
pip install numpy Pillow scipy pandas scikit-learn -q
pip install face-recognition deepface -q
pip install pygame -q

# Install optional (inpainting / advanced recognition)
echo "[5/5] Installing optional advanced dependencies..."
pip install diffusers transformers accelerate -q || echo "  (diffusers optional – skipped)"
pip install insightface onnxruntime -q || echo "  (insightface optional – skipped)"

echo ""
echo "============================================================"
echo "  Installation complete!"
echo "  Run:  source venv/bin/activate && python run.py"
echo "============================================================"
