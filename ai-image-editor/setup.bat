@echo off
setlocal
cd /d "%~dp0"
echo === Local AI Image Editor: setup ===
echo.

set "PY="
where py >nul 2>nul && py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
if not defined PY where py >nul 2>nul && py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && python -c "import sys" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then run setup.bat again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating a virtual environment in .venv ...
  %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"

"%VPY%" -m pip install --upgrade pip || goto :fail
"%VPY%" install_torch.py || goto :fail
"%VPY%" -m pip install --upgrade -r requirements.txt || goto :fail
rem Make sure nothing above swapped PyTorch for a CPU-only build.
"%VPY%" install_torch.py || goto :fail

echo.
echo Setup finished. Double-click start.bat to open the editor.
pause
exit /b 0

:fail
echo.
echo Setup failed. Scroll up to see the error.
pause
exit /b 1
