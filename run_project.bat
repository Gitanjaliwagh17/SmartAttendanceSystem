
@echo off
cd /d "%~dp0"

echo =====================================
echo    SMART ATTENDANCE SYSTEM
echo =====================================

echo.
echo [1] Checking virtual environment...

if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

if errorlevel 1 (
    echo Failed to activate virtual environment!
    pause
    exit /b 1
)

echo.
echo [2] Starting Smart Attendance...

python -u smart_attendance.py

pause
