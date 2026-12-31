@echo off
rem ============================================================
rem  qi dong  - start local llama-server (hon6 engine) from this folder only
rem  all paths are relative to this file (%~dp0), no drive letter needed
rem ============================================================
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0q4m.ps1" start %*
set RC=%ERRORLEVEL%
echo.
echo [exit %RC%]
pause
exit /b %RC%
