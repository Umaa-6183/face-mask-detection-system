@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo Starting Face Mask Detection System at http://localhost:5000
python main.py
pause
