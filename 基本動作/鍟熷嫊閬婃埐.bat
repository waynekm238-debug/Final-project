@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py hand_fighter_online.py
) else (
    python hand_fighter_online.py
)
echo.
pause
