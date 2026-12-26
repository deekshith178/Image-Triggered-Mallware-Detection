@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto failed
"%PY%" -c "import firebase_admin, firebase_admin.firestore" 2>nul
if errorlevel 1 (
    echo Installing Firebase dependencies in the project environment...
    "%PY%" -m pip install --disable-pip-version-check -c requirements-lock.txt -r requirements-firebase.txt
    if errorlevel 1 goto failed
)
set "STEGOSHIELD_REVIEW_PAUSE=1"
"%PY%" -m tools.firebase_review %*
if not errorlevel 1 exit /b 0
:failed
echo Firebase review did not start. Check the error above and docs\firebase.md.
pause
exit /b 1
