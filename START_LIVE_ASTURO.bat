@echo off
chcp 65001 >nul
cd /d "%~dp0"
title ASTURO LIVE SYSTEM - Real-Time OPi SSH Bridge
color 0b

:: Bebaskan port 8765 jika ada proses bridge lama yang masih menggantung
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8765 ^| findstr LISTENING') do (
    taskkill /F /PID %%a >nul 2>&1
)

:: Deteksi Python 3.13 (yang terpasang modul websockets)
set "PY_BIN=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)

echo =========================================================================
echo    ASTURO FALL DETECTION - ONE-CLICK REAL-TIME RUNNER
echo =========================================================================
echo  [Python Engine] : %PY_BIN%
echo  [Target Host]   : orangepizero.local (User: b02, Pass: capstone)
echo  [WebSocket]     : ws://127.0.0.1:8765
echo =========================================================================
echo.

echo [*] Menjalankan Server Bridge dan membuka Web Dashboard...
echo [*] Tekan Ctrl+C jika ingin mematikan sistem.
echo =========================================================================
echo.

"%PY_BIN%" live_ssh_bridge.py --host orangepizero.local --user b02 --password capstone --open-browser --auto-start

pause
