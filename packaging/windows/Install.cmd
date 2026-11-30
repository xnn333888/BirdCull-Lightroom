@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install.ps1" %*
if errorlevel 1 (
    echo See "%LOCALAPPDATA%\BirdCull\logs\install.log".
    if "%~1"=="" pause
    exit /b 1
)
