@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH=src"
set "PYTHONUTF8=1"
set "VIRTUAL_ENV="
set "PY=.venv\Scripts\python.exe"
set "PATH=%CD%\.deps\uv\Scripts;%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
echo Diffusion Wave Trainer - Windows x64 setup
echo Close the trainer before installing. Add model weights separately.

echo [1/4] Checking for uv and Windows libraries...
where uv.exe >nul 2>&1 && goto runtime
where winget.exe >nul 2>&1 || goto pip
winget.exe install --id astral-sh.uv --exact --source winget --scope user --silent --accept-source-agreements --accept-package-agreements
where uv.exe >nul 2>&1 && goto runtime
:pip
python.exe -m pip install --disable-pip-version-check --target ".deps\uv" "uv==0.9.4"
where uv.exe >nul 2>&1 && goto runtime
echo Could not obtain uv. Install uv or enable WinGet and try again.
goto fail

:runtime
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" goto runtime_install
if exist "%SystemRoot%\System32\msvcp140.dll" goto python_env
:runtime_install
winget.exe install --id Microsoft.VCRedist.2015+.x64 --exact --source winget --silent --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
    echo Install Microsoft Visual C++ Redistributable x64 and try again.
    goto fail
)

:python_env
echo [2/4] Setting up Python 3.13 in .venv...
uv.exe venv --python 3.13 --relocatable --allow-existing .venv
if errorlevel 1 goto fail
echo [3/4] Installing PyTorch CUDA 13.0, the interface and training dependencies...
uv.exe pip install --python "%PY%" --reinstall-package ideogram46-trainer --editable ".[gui,bnb,web,h3]" "torch==2.10.0+cu130" "tokenizers==0.22.2"
if errorlevel 1 goto fail
echo [4/4] Verifying the installation...
uv.exe pip check --python "%PY%"
if errorlevel 1 goto fail
"%PY%" -B tools\check_install.py
if errorlevel 1 goto fail
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $root=(Get-Location).Path; $link=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $root 'Diffusion Wave Trainer.lnk')); $link.TargetPath=Join-Path $root 'start.cmd'; $link.WorkingDirectory=$root; $link.IconLocation=(Join-Path $root 'src\trainer_app\brand\diffusionwave.ico')+',0'; $link.Description='Diffusion Wave Trainer'; $link.Save()"
if errorlevel 1 echo Could not create the shortcut. Use start.cmd to start the trainer.
echo Installation complete. Open "start.cmd".
popd
if /i not "%~1"=="--no-pause" if /i not "%~1"=="--sin-pausa" pause
exit /b 0

:fail
echo Installation failed. Check the message above.
popd
if /i not "%~1"=="--no-pause" if /i not "%~1"=="--sin-pausa" pause
exit /b 1
