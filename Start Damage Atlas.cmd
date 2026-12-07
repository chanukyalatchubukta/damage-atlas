@echo off
setlocal
cd /d "%~dp0"
where docker >nul 2>&1 || goto native
docker info >nul 2>&1 || goto native
docker compose up -d --build || goto failed
start "" "http://127.0.0.1:8742"
exit /b 0
:native
if not exist ".venv\Scripts\python.exe" py -3.13 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
start "" "http://127.0.0.1:8742"
".venv\Scripts\python.exe" app.py
exit /b %errorlevel%
:failed
echo Startup failed. See the error above.
pause
exit /b 1


