@echo off
chcp 65001 >nul
cd /d "%~dp0"
title UJI COBA BUZZER SEMUA PIN - ORANGE PI ZERO
color 0c

echo =========================================================================
echo    UJI COBA SEREMPAK SELURUH PIN GPIO (ORANGE PI ZERO)
echo =========================================================================
echo  [Petunjuk Wiring]:
echo    1. Kaki GND Buzzer (-)  -^> Wajib ke Pin Fisik 6 (GND)
echo    2. Kaki VCC Buzzer (+)  -^> Wajib ke Pin Fisik 2 (5V) atau Pin 1 (3.3V)
echo    3. Kaki I/O Signal (S)  -^> Tempelkan ke urutan ke-6 atau pin manapun
echo =========================================================================
echo.
echo [*] Membunyikan SELURUH pin GPIO serentak di Orange Pi...
echo.

set "PY_BIN=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY_BIN=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)

"%PY_BIN%" scratch\pulse_all_pins_now.py

echo.
echo =========================================================================
echo [*] Jika buzzer berbunyi, rangkaian kabel Anda sudah benar!
echo =========================================================================
pause
