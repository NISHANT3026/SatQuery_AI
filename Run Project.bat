@echo off
setlocal
title SatQuery_AI Launcher
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3.12 -m venv .venv
  if errorlevel 1 py -3 -m venv .venv
  if errorlevel 1 python -m venv .venv
  if errorlevel 1 goto fail
)

echo Checking Python dependencies...
call .venv\Scripts\python.exe -c "import numpy, rasterio, PIL, pypdf, onnxruntime"
if errorlevel 1 (
  echo Missing dependencies. Run .venv\Scripts\python.exe -m pip install -r requirements.txt once.
  goto fail
)

start http://127.0.0.1:7860
echo Starting SatQuery_AI at http://127.0.0.1:7860
call .venv\Scripts\activate.bat
python app.py
goto end

:fail
echo.
echo SatQuery_AI could not start. Check the error above.
pause
exit /b 1

:end
pause

