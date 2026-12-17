@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONPATH=src"
set "PYTHONHOME="
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\pythonw.exe" goto install
".venv\Scripts\python.exe" -B tools\check_install.py --quick
if not errorlevel 1 goto launch
:install
echo Preparing the training environment...
call "install.cmd" --no-pause
if errorlevel 1 goto fail
:launch
if /i "%~1"=="--check" goto check
if /i "%~1"=="--desktop" goto desktop
".venv\Scripts\python.exe" -B -m trainer_app.server %*
if errorlevel 1 goto fail
popd
exit /b 0
:desktop
start "" ".venv\Scripts\pythonw.exe" -B "trainer.pyw"
if errorlevel 1 goto fail
popd
exit /b 0
:check
".venv\Scripts\python.exe" -B -m trainer_app.server --check
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -B tools\check_install.py --desktop
if errorlevel 1 goto fail
popd
exit /b 0
:fail
echo Could not start the trainer. Check the output from install.cmd.
popd
if /i not "%~1"=="--check" pause
exit /b 1
