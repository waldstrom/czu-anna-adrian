@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ERRORLEVEL="
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
rem Only request explicit installations. A probe must never install the default Python.
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYTHON_MANAGER_DEFAULT_PLATFORM=-64"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYLAUNCHER_DRYRUN="
set "RUNTIME="
set "TAG="
pushd "%~dp0"
if not "%errorlevel%"=="0" goto :foldererror
if not exist "scripts\studio_setup.py" goto :incomplete
if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" set "PATH=%PATH%;%ProgramFiles%\NVIDIA Corporation\NVSMI"
echo Starting Deer Studio. Checking Python before NVIDIA acceleration.
if defined STUDIO_PYTHON goto :custom

rem Search PATH explicitly so an executable in the project cannot shadow a system tool.
for %%I in (py.exe) do set "LAUNCHER=%%~$PATH:I"
for %%I in (pymanager.exe) do set "MANAGER=%%~$PATH:I"
for %%I in (winget.exe) do set "WINGET=%%~$PATH:I"
for %%I in (python3.12.exe) do set "VERSIONED=%%~$PATH:I"
for %%I in (python.exe) do set "DIRECT=%%~$PATH:I"
if /i "%DIRECT%"=="%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe" set "DIRECT="
call :find312
if defined RUNTIME goto :start

rem Prefer a compatible Python already on this computer to a new installation.
set "CHECK=--probe-compatible"
call :probe "%DIRECT%"
for %%V in (3.13 3.11 3.14 3.10) do (
    call :probe "%LAUNCHER%" -%%V
    if /i not "%MANAGER%"=="%LAUNCHER%" call :probe "%MANAGER%" -%%V
)
if defined RUNTIME goto :start

echo Deer Studio needs a working 64-bit Python. Trying to install Python 3.12 for this user.
rem A legacy py.exe treats "install" as a local script name.
if not defined MANAGER if not exist "install" set "MANAGER=%LAUNCHER%"
if not defined MANAGER goto :winget
echo Trying the Python install manager. This may take a few minutes.
"%MANAGER%" install 3.12
echo Python manager returned %errorlevel%. Checking the interpreter.
call :find312
if defined RUNTIME goto :start

:winget
if not defined WINGET goto :nopython
echo Trying Python 3.12 from Windows Package Manager.
"%WINGET%" install --id Python.Python.3.12 --exact --source winget --scope user --architecture x64 --silent --disable-interactivity --override "/quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0"
echo WinGet returned %errorlevel%. Checking the interpreter.
call :find312
if defined RUNTIME goto :start

:nopython
echo Could not find or install 64-bit Python with venv and ensurepip.
echo Check your internet connection or ask your administrator to install Python 3.12 x64.
echo With the Python install manager, try: py install 3.12
echo Then double-click this launcher again. See docs\install.md.
goto :error

:custom
set "CHECK=--probe-compatible"
call :probe "%STUDIO_PYTHON%"
if defined RUNTIME goto :start
echo STUDIO_PYTHON does not point to a supported Python executable.
echo Use a full path to 64-bit Python 3.12 with venv and ensurepip.
echo Clear STUDIO_PYTHON to enable automatic installation.
goto :error

:find312
set "CHECK=--probe-312"
call :probe "%LAUNCHER%" -3.12
if /i not "%MANAGER%"=="%LAUNCHER%" call :probe "%MANAGER%" -3.12
call :probe "%VERSIONED%"
call :probe "%DIRECT%"
rem WinGet can finish before the current console sees any PATH change.
call :probe "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :probe "%ProgramFiles%\Python312\python.exe"
exit /b 0

:probe
if defined RUNTIME exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
rem Only a real interpreter that ran our checks returns 73. A shim can exit
rem with 0 or a negative Windows status even when no runtime was launched.
"%~1" %2 -I scripts\studio_setup.py %CHECK% >nul 2>&1
if not "%errorlevel%"=="73" exit /b 0
set "RUNTIME=%~1"
set "TAG=%2"
exit /b 0

:start
"%RUNTIME%" %TAG% -I scripts\studio_setup.py %*
set "RESULT=%errorlevel%"
if "%RESULT%"=="0" goto :done
echo Deer Studio setup or startup failed with exit code %RESULT%.
echo Read the error above and see docs\install.md or the setup.log in your project workspace.
echo To skip NVIDIA setup, run launch_deer_studio.bat --cpu
echo If the port is busy, try launch_deer_studio.bat --port 8766
goto :error

:incomplete
echo Missing scripts\studio_setup.py. Extract the entire project ZIP first.
:error
popd
goto :failed
:foldererror
echo Could not open the project folder. Extract the ZIP into a writable folder.
:failed
pause
exit /b 1
:done
popd
exit /b 0
