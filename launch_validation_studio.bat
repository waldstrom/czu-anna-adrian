@echo off
setlocal
cd /d "%~dp0"
set "STUDIO_PYTHON=python"
where py >nul 2>nul
if not errorlevel 1 set "STUDIO_PYTHON=py -3"
%STUDIO_PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 'Python 3.10 or newer is required')"
if errorlevel 1 goto :error
if not exist ".validation-venv\Scripts\python.exe" (
  %STUDIO_PYTHON% -m venv .validation-venv
  if errorlevel 1 goto :error
)
.validation-venv\Scripts\python.exe -c "import hashlib,pathlib,sys; p=pathlib.Path('.validation-venv/requirements.sha256'); h=hashlib.sha256(pathlib.Path('requirements-studio.txt').read_bytes()).hexdigest(); sys.exit(0 if p.exists() and p.read_text()==h else 1)"
if errorlevel 1 (
  .validation-venv\Scripts\python.exe -m pip install -r requirements-studio.txt
  if errorlevel 1 goto :error
  .validation-venv\Scripts\python.exe -c "import hashlib,pathlib; pathlib.Path('.validation-venv/requirements.sha256').write_text(hashlib.sha256(pathlib.Path('requirements-studio.txt').read_bytes()).hexdigest())"
)
.validation-venv\Scripts\python.exe -m validation_studio --open %*
if errorlevel 1 goto :error
exit /b 0
:error
echo.
echo Validation Studio could not start. Read the error above.
echo Install Python 3.10 or newer with pip and venv, then try again.
pause
exit /b 1
