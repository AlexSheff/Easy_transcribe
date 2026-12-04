@echo off
cd /d "%~dp0"
echo ===================================================
echo   EASY TRANSCRIBER - STARTING APPLICATION
echo ===================================================
echo.
echo Opening http://localhost:3001 in your browser...
echo.
start http://localhost:3001
call npm run dev -- --port 3001
echo.
pause
