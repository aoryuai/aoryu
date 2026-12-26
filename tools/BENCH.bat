@echo off
rem AORYU workspace benchmark helper.
rem Uses the local AORYU CLI to show model/runtime status and run a quick local check.
rem For full checks use: python tools\check
setlocal
cd /d "%~dp0\.."
if exist "target\debug\aoryu.exe" (
  set "AORYU=target\debug\aoryu.exe"
) else if exist "target\release\aoryu.exe" (
  set "AORYU=target\release\aoryu.exe"
) else (
  echo AORYU binary not found. Build it first: cargo build -p aoryu-cli
  exit /b 1
)
echo AORYU quick benchmark/status
echo.
"%AORYU%" models status %*
set "RC=%ERRORLEVEL%"
echo.
echo Tip: run python tools\check for workspace validation.
exit /b %RC%
