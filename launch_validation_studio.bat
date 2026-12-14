@echo off
setlocal
set "PYTHONUTF8=1"
if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "PATH=%PATH%;%ProgramFiles%\NVIDIA Corporation\NVSMI"
echo Starting Deer Studio. NVIDIA acceleration is checked automatically.
cd /d "%~dp0"
if errorlevel 1 goto :error
if defined STUDIO_PYTHON goto :custom
where py >nul 2>nul
if errorlevel 1 goto :python
py -3.12 -V >nul 2>nul
if errorlevel 1 goto :anyversion
py -3.12 scripts\studio_setup.py %*
goto :done
:anyversion
py -3 scripts\studio_setup.py %*
goto :done
:python
python scripts\studio_setup.py %*
goto :done
:custom
"%STUDIO_PYTHON%" scripts\studio_setup.py %*
:done
if errorlevel 1 goto :error
exit /b 0
:error
echo.
echo Deer Studio could not start. Read the error above and see docs\install.md.
echo To skip NVIDIA setup, run launch_validation_studio.bat --cpu
echo Install 64-bit Python 3.12 with pip and venv. If the port is busy try
echo   launch_validation_studio.bat --port 8766
pause
exit /b 1
