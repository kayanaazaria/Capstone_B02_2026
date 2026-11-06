@echo off
chcp 65001 >nul
cd /d "%~dp0"
title DIAGNOSTIK KONEKSI ORANGE PI ZERO
color 0e

set "PY_BIN=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)

"%PY_BIN%" scratch\diagnose_network.py

echo.
pause
