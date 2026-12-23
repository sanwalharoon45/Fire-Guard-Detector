@echo off
REM FireGuard - double-click to run on Windows
cd /d "%~dp0"
echo Installing / checking packages (first time takes a few minutes)...
py -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo ERROR: pip install failed. Is Python installed? Get it from python.org
  echo During install, tick "Add Python to PATH".
  pause
  exit /b 1
)
echo.
echo Starting FireGuard... then open http://127.0.0.1:5000
echo Login: admin / admin123   (change it in .env)
echo Press Ctrl+C to stop.
py app.py
pause
