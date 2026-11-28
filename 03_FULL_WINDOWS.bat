@echo off
setlocal
cd /d "%~dp0"
if not exist "data\CMAPSSData.zip" (
  echo ERROR: put CMAPSSData.zip into the data folder.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run_research.py --profile full --epochs 150 --seeds 17 42 73 --out outputs\full --data data\CMAPSSData.zip
if errorlevel 1 (
  echo ERROR: full experiment failed.
  pause
  exit /b 1
)
echo FULL RUN COMPLETED. Results in outputs\full
pause
