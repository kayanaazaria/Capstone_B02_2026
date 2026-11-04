@echo off
setlocal enabledelayedexpansion
title ASTURO Fall Detection - Simulasi Offline (Tanpa Orange Pi)
color 0B

echo =========================================================================
echo    ASTURO FALL DETECTION - MODE SIMULASI REAL-TIME OFFLINE
echo    (Dapat Dijalankan Kapan Saja Tanpa Perangkat Hardware Orange Pi)
echo =========================================================================
echo.

:: 1. Deteksi Python lokal
set "PY_EXE="
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) else (
    for /f "delims=" %%i in ('where python 2^>nul') do (
        if not defined PY_EXE set "PY_EXE=%%i"
    )
)

if not defined PY_EXE (
    echo [ERROR] Python tidak ditemukan di sistem Windows.
    echo Silakan install Python 3.10+ dari python.org.
    pause
    exit /b 1
)

echo  [Python Engine] : !PY_EXE!
echo  [Mode]          : Simulasi Streaming CSI Nyata (30 Hz)
echo  [WebSocket]     : ws://127.0.0.1:8765
echo  [Target File]   : Tampilan UI/Lab N208 - Rekaman 1 (152751)/csi_live_norm_20261024_152751.csv
echo =========================================================================
echo.

:: 2. Bersihkan port 8765 jika ada proses lama yang masih berjalan
for /f "tokens=5" %%a in ('netstat -ano 2^>nul ^| findstr :8765 ^| findstr LISTENING') do (
    taskkill /F /PID %%a >nul 2>&1
)

:: 3. Jalankan bridge dalam mode simulasi offline dan buka dashboard browser
echo [*] Menjalankan Server Bridge Simulasi dan membuka Web Dashboard...
echo [*] Tekan Ctrl+C di terminal ini jika ingin menghentikan sistem.
echo =========================================================================
echo.

"!PY_EXE!" live_ssh_bridge.py --sim --open-browser

pause
