@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m tools.local_review --verify
set "result=%errorlevel%"
pause
exit /b %result%
