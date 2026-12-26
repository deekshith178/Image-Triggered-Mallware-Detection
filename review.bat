@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m tools.local_review %*
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
