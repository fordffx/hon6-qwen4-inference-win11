@echo off
rem ============================================================
rem  zi jian - accounting only: reads the GGUF header + your machine state,
rem  loads NO model and creates NO GPU context
rem ============================================================
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0q4m.ps1" check %*
set RC=%ERRORLEVEL%
echo.
echo [exit %RC%]
pause
exit /b %RC%
