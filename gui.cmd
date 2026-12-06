@echo off
rem Launches the tray GUI with pythonw so no console window sticks around.
setlocal
pushd "%~dp0"

set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
    echo No virtual environment found. Run run.cmd once to create it.
    popd
    exit /b 1
)

start "autotranspose" "%PYW%" -m autotranspose gui
popd
