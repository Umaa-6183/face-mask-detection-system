#!/bin/bash
# Minimal install (no GPU, no Stable Diffusion)
pip install flask flask-socketio eventlet
pip install opencv-python mediapipe ultralytics
pip install numpy Pillow scipy pandas
pip install face-recognition pygame
echo "Minimal install done. Run: python run.py"
