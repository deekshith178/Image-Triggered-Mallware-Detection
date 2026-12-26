@echo off
REM Starts the StegoShield API and then the mail watcher (for Task Scheduler "At log on").
REM PROJECT defaults to the repo root (the folder above automation\).
set WATCHER=%~dp0
for %%I in ("%~dp0..") do set PROJECT=%%~fI
REM Port must match STEGO_API_URL in watcher.env
set PORT=8765

start "StegoShield API" /min cmd /c "cd /d "%PROJECT%" && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%"

REM The watcher retries until the API is ready; this pause only avoids early warnings.
timeout /t 120 /nobreak >nul

cd /d "%WATCHER%"
"%PROJECT%\.venv\Scripts\python.exe" stego_mail_watcher.py
