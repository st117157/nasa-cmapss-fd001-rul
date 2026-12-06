@echo off
setlocal
cd /d "%~dp0"
if not exist "data\CMAPSSData.zip" (
  echo ERROR: put CMAPSSData.zip into the data folder.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" compare_baselines.py --data data\CMAPSSData.zip --out outputs\baselines_test --seeds 42 --epochs 5
if errorlevel 1 (
  echo ERROR: comparison smoke test failed.
  pause
  exit /b 1
)
echo Smoke test completed. Results in outputs\baselines_test
pause
