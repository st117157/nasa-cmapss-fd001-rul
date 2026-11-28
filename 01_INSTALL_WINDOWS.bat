@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available())"
if errorlevel 1 goto failed
echo Installation completed.
pause
exit /b 0
:failed
echo ERROR: installation failed. See log above.
pause
exit /b 1
