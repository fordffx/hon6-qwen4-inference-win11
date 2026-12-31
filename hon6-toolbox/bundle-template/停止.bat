@echo off
rem ============================================================
rem  ting zhi - stop ONLY the process recorded in state\q4m.pid
rem  never kills by process name
rem ============================================================
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0q4m.ps1" stop %*
set RC=%ERRORLEVEL%
echo.
echo [exit %RC%]
pause
exit /b %RC%
