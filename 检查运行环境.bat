@echo off
rem Check Python / Cellpose environment (ASCII-only on purpose).
setlocal
set "ROOT=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%launcher_gui.ps1" -CheckOnly
echo.
pause
endlocal
