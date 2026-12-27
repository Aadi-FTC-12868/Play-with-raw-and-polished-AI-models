@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (python web.py %*) else (py -3 web.py %*)
if errorlevel 1 pause
