@echo off
setlocal
cd /d "%~dp0"
if not exist "data\CMAPSSData.zip" (
  echo ERROR: put CMAPSSData.zip into the data folder.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run_research.py --profile smoke --epochs 5 --seeds 42 --out outputs\smoke --data data\CMAPSSData.zip
if errorlevel 1 (
  echo ERROR: smoke test failed.
  pause
  exit /b 1
)
echo TEST OK. Results in outputs\smoke
pause
