@echo off
setlocal
title Easy TScribe - Neural Speech ^& Diarization Suite
cd /d "%~dp0"

echo ====================================================================
echo             EASY TSCRIBE - ALL-IN-ONE SYSTEM LAUNCHER
echo   Local Offline Whisper + Neural Speaker Diarization (100%% Private)
echo ====================================================================
echo.

:: 1. Verify Node.js and dependencies
where node >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not found in system PATH.
    echo Please install Node.js 18+ from https://nodejs.org/
    pause
    exit /b 1
)

if not exist node_modules (
    echo [*] First-time setup detected: installing frontend dependencies...
    call npm install --legacy-peer-deps
    if errorlevel 1 (
        echo [ERROR] npm install failed. Please verify your connection.
        pause
        exit /b 1
    )
)

:: 2. Ensure transcripts output folder exists in project directory
if not exist "transcripts" (
    mkdir "transcripts"
    echo [*] Initialized auto-save transcripts folder: %CD%\transcripts
)

:: 3. Check if local Python engine is already responding on 127.0.0.1:8000
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if not errorlevel 1 (
    echo [*] Local Python engine is already running on http://127.0.0.1:8000
    echo [!] Note: if you just updated the app, close the old Python window and restart start.bat.
    goto :start_ui
)

:: 4. Locate Python interpreter (prefer local venv if present)
set "PY_CALL="
if exist ".venv\Scripts\python.exe" set PY_CALL="%CD%\.venv\Scripts\python.exe"
if not defined PY_CALL if exist "venv\Scripts\python.exe" set PY_CALL="%CD%\venv\Scripts\python.exe"
if not defined PY_CALL (
    where python >nul 2>&1
    if not errorlevel 1 set PY_CALL=python
)
if not defined PY_CALL (
    where py >nul 2>&1
    if not errorlevel 1 set PY_CALL=py -3
)

if not defined PY_CALL (
    echo [!] Python not found. Install Python 3.10+ and run: pip install -r requirements.txt
    goto :start_ui
)

%PY_CALL% -c "import faster_whisper" >nul 2>&1
if errorlevel 1 (
    echo [!] Python packages are missing for %PY_CALL%. Run: pip install -r requirements.txt
    echo [!] The UI will start, but transcription will not work until the server runs.
    goto :start_ui
)

echo [*] Starting local engine ^(%PY_CALL%^). Strict offline mode: HF_HUB_OFFLINE=1
start "Easy TScribe - Local Python Engine" /min cmd /c "%PY_CALL% server_faster_whisper.py || (echo. & echo [ERROR] Local Python server stopped unexpectedly. & pause)"

echo [*] Waiting for http://127.0.0.1:8000 to respond...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; exit 1" >nul 2>&1
if errorlevel 1 (
    echo [!] Local Python server did not respond on http://127.0.0.1:8000 yet. Check the minimized Python window.
) else (
    echo [+] Local Python engine ready on http://127.0.0.1:8000
)

:start_ui
:: 5. Launch web application in browser and start dev server
echo.
echo [*] Starting Easy TScribe on http://localhost:3001 ...
echo [*] Generated markdown transcripts will automatically be saved to:
echo     %CD%\transcripts
echo.
start http://localhost:3001

call npm run dev -- --port 3001

pause
