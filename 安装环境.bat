@echo off
rem ============================================================
rem  Four-colour fluorescence statistics tool - offline setup
rem  Run this ONCE (double-click). It creates .venv and installs
rem  every dependency from the local wheelhouse folder.
rem  ASCII only on purpose: avoids console code-page problems.
rem ============================================================
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
cd /d "%ROOT%"

echo ==============================
echo  Step 1 / 3 - find Python 3.12
echo ==============================
set "PYEXE="
py -3.12 -c "import sys" >nul 2>nul && set "PYEXE=py -3.12"
if not defined PYEXE (
  py -3.11 -c "import sys" >nul 2>nul && set "PYEXE=py -3.11"
)
if not defined PYEXE (
  python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>nul && set "PYEXE=python"
)
if not defined PYEXE (
  echo.
  echo ERROR: no Python 3.11 / 3.12 found.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH", then run this file again.
  echo.
  pause
  exit /b 1
)
echo Using: %PYEXE%
%PYEXE% -c "import sys; print(sys.version)"

echo.
echo ==============================
echo  Step 2 / 3 - create .venv
echo ==============================
if exist ".venv\Scripts\python.exe" (
  echo .venv already exists, reusing it.
) else (
  %PYEXE% -m venv .venv
  if errorlevel 1 (
     echo ERROR: failed to create .venv
     pause
     exit /b 1
  )
)

echo.
echo ==============================
echo  Step 3 / 3 - install dependencies
echo ==============================
set "INSTALL_OK=0"
if exist "wheelhouse\*.whl" (
  echo Found local wheelhouse - trying offline install first ...
  ".venv\Scripts\python.exe" -m pip install --no-index --find-links "wheelhouse" -r requirements.txt --disable-pip-version-check
  if not errorlevel 1 set "INSTALL_OK=1"
)
if "!INSTALL_OK!"=="0" (
  echo Installing dependencies from PyPI ^(Tsinghua mirror^)...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple
  if errorlevel 1 (
    echo.
    echo Mirror install failed for some packages. Trying official PyPI / CPU torch ...
    ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check
  )
)

echo.
echo ==============================
echo  Verify
echo ==============================
".venv\Scripts\python.exe" launcher.py --check
if errorlevel 1 (
  echo.
  echo Some components are still missing. Read the list above.
  echo If it is only the CPSAM model, that file is already in models\ - the
  echo check may simply have not found it; the tool still opens.
)
echo.
echo Done. Now double-click  启动.bat  (or 启动四色荧光统计工具.bat).
pause
endlocal
