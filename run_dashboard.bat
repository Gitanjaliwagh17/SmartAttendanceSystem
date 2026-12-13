@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Virtual environment not found. Create it and install your existing project dependencies first.
  pause
  exit /b 1
)
call venv\Scripts\activate.bat
python -c "import flask" 2>nul
if errorlevel 1 (
  echo Installing Flask...
  python -m pip install -r requirements-dashboard.txt
)
echo Starting Smart Attendance Dashboard...
python dashboard_app.py
pause
