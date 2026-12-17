@echo off
title SwarmLab Purple Dashboard
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
 echo Python not found. Install Python 3.9+ and enable Add Python to PATH.
 pause
 exit /b 1
)
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
 echo Package installation failed. Check internet connection.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
