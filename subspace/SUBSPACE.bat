@echo off
REM SUBSPACE — Portable Launcher
REM Author: mr.robot (mr.robotic@googlemail.com)
setlocal
cd /d "%~dp0"
python main.py
if errorlevel 1 (
    echo.
    echo [SUBSPACE] Startup failed. Ensure Python 3.11+ and requirements.txt are installed.
    pause
)
