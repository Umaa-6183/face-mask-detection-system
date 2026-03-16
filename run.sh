#!/usr/bin/env bash
# Quick launch – activates venv and starts the server
cd "$(dirname "$0")"
source venv/bin/activate 2>/dev/null || true
echo "Starting Face Mask Detection System at http://localhost:5000"
python main.py
