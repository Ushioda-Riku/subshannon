@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\subshannon_auto.ps1" -Action compress -Mode progressive -SplitSizeBytes 45000000 %*
echo.
pause
