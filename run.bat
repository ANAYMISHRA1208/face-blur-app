@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
set "PYTHON="
for %%V in (3.13 3.12 3.11) do (
  if not defined PYTHON (
    py -%%V --version >nul 2>&1
    if not errorlevel 1 set "PYTHON=py -%%V"
  )
)
if not defined PYTHON (
  python -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))" >nul 2>&1
  if errorlevel 1 goto missing
  set "PYTHON=python"
)
%PYTHON% -m venv .venv
if errorlevel 1 goto failed
:install
if exist ".venv\.installed" goto launch
echo Installing dependencies for the first run...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo installed>".venv\.installed"
:launch
echo Starting Face Blur Studio...
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:missing
echo Please install 64-bit Python 3.11-3.13 with the Python Launcher, then run this file again.
pause
exit /b 1
:failed
echo Setup or startup failed. Check the message above. You can retry this file.
pause
exit /b 1
