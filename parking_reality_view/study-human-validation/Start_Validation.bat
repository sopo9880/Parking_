@echo off
setlocal
cd /d "%~dp0"
set "PARK_REVIEW_PY=%USERPROFILE%\OneDrive\Desktop\parking_slot_engine\user_data\autonomous_research\venv\Scripts\python.exe"
if exist "%PARK_REVIEW_PY%" (
  "%PARK_REVIEW_PY%" server.py %*
) else (
  py -3 server.py %*
)
if errorlevel 1 pause
endlocal
