@echo off
rem Start the tool with the bundled .venv if it exists, otherwise fall back
rem to whatever Python is on PATH.
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "%ROOT%launcher.py" %*
) else (
  echo .venv not found - running the environment check first.
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%launcher_gui.ps1"
)
if errorlevel 1 (
  echo.
  echo Start failed. Run 检查运行环境.bat to see what is missing.
  pause
)
endlocal
