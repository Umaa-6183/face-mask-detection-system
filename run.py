#!/usr/bin/env python3
"""
Face Mask Detection System – Entry Point
Run with:  python run.py
Then open: http://localhost:5000
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_dependencies():
    missing = []
    try: import flask
    except: missing.append("flask")
    try: import flask_socketio
    except: missing.append("flask-socketio")
    try: import cv2
    except: missing.append("opencv-python")
    try: import numpy
    except: missing.append("numpy")
    try: import PIL
    except: missing.append("Pillow")
    if missing:
        print(f"[!] Missing packages: {', '.join(missing)}")
        print(f"    Install with: pip install {' '.join(missing)}")
        return False
    return True

if __name__ == "__main__":
    if not check_dependencies():
        sys.exit(1)

    print("=" * 60)
    print("  🎭 Face Mask Detection & Compliance System")
    print("  ─────────────────────────────────────────")
    print("  URL   : http://localhost:5000")
    print("  Camera: Live feed with MJPEG streaming")
    print("  Upload: Images (JPG/PNG) + Videos (MP4/AVI)")
    print("  Click : Masked face → identity reveal")
    print("=" * 60)

    from main import app, socketio, config
    socketio.run(
        app,
        host=config.HOST,
        port=config.PORT,
        debug=False,
        allow_unsafe_werkzeug=True
    )
