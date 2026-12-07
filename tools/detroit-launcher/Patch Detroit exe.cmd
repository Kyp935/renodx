@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0patch-detroit-exe.ps1" %*
echo.
pause
