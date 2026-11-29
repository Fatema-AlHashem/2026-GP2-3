@echo off
rem Eyecept local launcher (portable). Starts the server and opens the browser.
rem Python is chosen automatically: .venv in this folder, then the "py" launcher (3.12), then "python".

rem Save annotated Monitoring MP4 uploads and their frame measurements (1 = on, 0 = off).
set "SAVE_PROCESSED_MP4=1"
set "HEAD_MODEL=directmhp"
set "DIRECTMHP_CONF=0.40"
set "EYECEPT_SMS_ENABLED=0"
rem Change these defaults, or set the environment variables before launching.
if not defined EYECEPT_PIPELINE_MODE set "EYECEPT_PIPELINE_MODE=pytorch_corrected"
if not defined EYECEPT_PERSON_CONFIDENCE set "EYECEPT_PERSON_CONFIDENCE=0.25"

cd /d "%~dp0"

set "EYECEPT_PY=python"
where py >nul 2>&1 && set "EYECEPT_PY=py -3.12"
if exist ".venv\Scripts\python.exe" set "EYECEPT_PY=.venv\Scripts\python.exe"

start /min "Eyecept Server" cmd /k "%EYECEPT_PY% main.py"

:WAIT_FOR_SERVER
powershell -Command "try { Invoke-WebRequest http://127.0.0.1:5000 -UseBasicParsing -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"

if errorlevel 1 (
    timeout /t 1 /nobreak >nul
    goto WAIT_FOR_SERVER
)

start "" http://127.0.0.1:5000

exit
