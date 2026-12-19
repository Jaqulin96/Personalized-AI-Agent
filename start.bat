@echo off
title Personalized Resume AI Agent - M Jaqulin Simran
cd /d "%~dp0"

set "ANACONDA_ROOT=C:\ProgramData\Anaconda3"
if exist "%ANACONDA_ROOT%\python.exe" (
    set "PATH=%ANACONDA_ROOT%;%ANACONDA_ROOT%\Library\bin;%ANACONDA_ROOT%\Scripts;%PATH%"
    set "PY_CMD=%ANACONDA_ROOT%\python.exe"
) else (
    set "PY_CMD=python"
)

echo Starting Personalized Resume AI Agent at http://127.0.0.1:5050 ...
start "" "http://127.0.0.1:5050"
"%PY_CMD%" app.py
pause
