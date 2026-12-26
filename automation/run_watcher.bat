@echo off
REM Starts the mail watcher. Edit PYTHON if the project venv lives elsewhere.
cd /d "%~dp0"
set PYTHON=python
if exist "%~dp0..\.venv\Scripts\python.exe" set PYTHON=%~dp0..\.venv\Scripts\python.exe
"%PYTHON%" stego_mail_watcher.py %*
