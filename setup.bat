@echo off
REM =============================================================
REM  Face Mask Detection System – Windows Setup Script
REM =============================================================

echo.
echo ============================================================
echo   Face Mask Detection System - Windows Setup
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

echo [INFO] Python found
echo [INFO] Creating virtual environment...
python -m venv venv

echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

echo [INFO] Upgrading pip...
python -m pip install --upgrade pip -q

echo [INFO] Installing core packages...
pip install flask flask-socketio eventlet opencv-python numpy Pillow scipy pandas -q

echo [INFO] Installing YOLOv8...
pip install ultralytics -q

echo [INFO] Installing MediaPipe...
pip install mediapipe -q

echo [INFO] Installing face recognition (may take a while)...
pip install cmake -q
pip install dlib -q
pip install face-recognition -q
pip install deepface -q

echo [INFO] Installing additional packages...
pip install filterpy scikit-learn imutils pygame -q

echo [INFO] Creating directories...
if not exist "known_faces" mkdir known_faces
if not exist "uploads" mkdir uploads
if not exist "models" mkdir models
if not exist "logs" mkdir logs
if not exist "exports" mkdir exports

echo [INFO] Pre-fetching YOLOv8 weights...
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>nul || echo Note: weights will download on first run

echo.
echo ============================================================
echo   Setup complete!
echo   Run:  venv\Scripts\activate.bat
echo         python main.py
echo   Open: http://localhost:5000
echo ============================================================
echo.
pause
