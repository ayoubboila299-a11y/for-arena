@echo off
title Skin Discord Bot
cd /d %~dp0
echo ============================================
echo    Skin Discord Bot - launcher
echo ============================================
echo.

REM --- find Python (prefer the py launcher) ---
set PY=python
py --version >nul 2>nul
if not errorlevel 1 set PY=py
%PY% --version >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found!
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo IMPORTANT: tick "Add python.exe to PATH" during setup, then run start.bat again.
    pause
    exit /b 1
)

REM --- virtual environment (created once) ---
if not exist .venv\Scripts\python.exe (
    echo [*] First run: creating virtual environment...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)
call .venv\Scripts\activate.bat

REM --- dependencies (installed/updated every run, fast when up to date) ---
echo [*] Installing/updating packages...
python -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection.
    pause
    exit /b 1
)

REM --- .env file ---
if not exist .env (
    echo.
    echo [!] No .env file found - creating one from .env.example
    copy .env.example .env >nul
    echo [!] Opening it now: paste your DISCORD_TOKEN inside, save, close,
    echo     then run start.bat again to start the bot.
    echo     Token help: see README.md in this folder.
    notepad .env
    pause
    exit /b 0
)

echo.
echo [*] Checking for bot updates (needs internet, skipped if offline)...
powershell -NoProfile -Command "$files=@('bot.py','ai_backends.py','skinengine.py','sources.py'); foreach($f in $files){ try { Invoke-WebRequest -UseBasicParsing -Uri ('https://raw.githubusercontent.com/ayoubboila299-a11y/for-arena/arena/848edea1-for-arena/Skin_Discord_Bot/'+$f) -OutFile $f -TimeoutSec 25 } catch { } }"
echo [*] Starting the bot...  (press Ctrl+C to stop)
echo.
python bot.py
echo.
echo [Bot stopped]
pause
