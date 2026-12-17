@echo off
setlocal
rem Build deploy-scripts.zip from deploy\windows into dist\.
rem Usage: scripts\deploy-package.bat
set "REPO=%~dp0.."
set "SRC=%REPO%\deploy\windows"
set "OUTDIR=%REPO%\dist"
set "OUT=%OUTDIR%\deploy-scripts.zip"

if not exist "%SRC%" (
  echo [deploy-package] missing %SRC% 1>&2
  exit /b 1
)
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
if exist "%OUT%" del "%OUT%"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Compress-Archive -Path '%SRC%\*.ps1','%SRC%\README.md' -DestinationPath '%OUT%' -Force"
if errorlevel 1 (
  echo [deploy-package] Compress-Archive failed 1>&2
  exit /b 2
)
echo [deploy-package] wrote %OUT%
endlocal
