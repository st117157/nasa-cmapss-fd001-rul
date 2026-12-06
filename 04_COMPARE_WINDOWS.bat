@echo off
setlocal
cd /d "%~dp0"
if not exist "data\CMAPSSData.zip" (
  echo ERROR: put CMAPSSData.zip into the data folder.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" compare_baselines.py --data data\CMAPSSData.zip --out outputs\baselines --seeds 17 42 73 --epochs 150
if errorlevel 1 (
  echo ERROR: comparison failed.
  pause
  exit /b 1
)
echo Comparison completed. Results in outputs\baselines
pause
