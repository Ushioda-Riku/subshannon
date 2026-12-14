@echo off
chcp 65001 > nul
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\subshannon_auto.ps1" -Action compress -Mode lossy %*
echo.
pause
