@echo off
REM FireGuard - train YOLO on this Windows computer (double-click)
cd /d "%~dp0"
echo ============================================================
echo  FireGuard YOLO Training
echo ============================================================
echo.
echo Checking for NVIDIA graphics card (GPU)...
nvidia-smi -L
if errorlevel 1 (
  echo.
  echo WARNING: No NVIDIA GPU found, or driver not installed.
  echo Training on CPU is VERY slow - 50 epochs can take days.
  echo Recommended: use the free Google Colab notebook instead:
  echo   Train_YOLO_Fire_Smoke_Colab.ipynb
  echo.
  set /p CONTINUE=Type Y and press Enter to continue on CPU anyway, or close this window:
  if /i not "%CONTINUE%"=="Y" exit /b 1
)
echo.
echo Step 1: Installing YOLO packages (large download, first time only)...
py -m pip install -r requirements-yolo.txt
if errorlevel 1 (
  echo ERROR: install failed. Check internet and Python installation.
  pause
  exit /b 1
)
echo.
echo Step 2: Checking dataset folder...
py tools\prepare_dataset.py
if errorlevel 1 (
  echo.
  echo Dataset not ready yet. Do this first:
  echo  1. Download: https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo
  echo  2. Unzip it inside the "dataset" folder of this project
  echo  3. Double-click train_windows.bat again
  pause
  exit /b 1
)
echo.
set /p EPOCHS=How many epochs? Press Enter for 50, or type 5 for a quick test:
if "%EPOCHS%"=="" set EPOCHS=50
echo.
echo Step 3: Training for %EPOCHS% epochs. Keep this window open.
echo Do not turn off the computer during training.
py tools\train_yolo.py --data dataset\data.yaml --epochs %EPOCHS%
if errorlevel 1 (
  echo.
  echo Training failed. Take a screenshot of the error and send it to Muse.
  pause
  exit /b 1
)
echo.
echo ============================================================
echo  DONE! best.pt is now in the models folder.
echo  Run run_windows.bat - dashboard should say Engine: YOLO
echo ============================================================
pause
