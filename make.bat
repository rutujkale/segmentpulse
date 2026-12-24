@echo off
rem Windows stand-in for make: "make data" in cmd, ".\make data" in PowerShell.
setlocal
set PYTHONPATH=%~dp0src
pushd "%~dp0"
if "%1"=="lint" (python -m ruff check .) else (python -m segmentpulse %*)
set CODE=%ERRORLEVEL%
popd
exit /b %CODE%
