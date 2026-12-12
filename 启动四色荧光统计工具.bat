@echo off
rem Start the tool (ASCII-only on purpose).
setlocal
set "ROOT=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%launcher_gui.ps1"
if errorlevel 1 (
  echo.
  echo Failed to start. Double-click the environment-check bat to see why.
  pause
)
endlocal
