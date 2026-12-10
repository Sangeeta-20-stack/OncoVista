@echo off
setlocal
title OncoVista Application Launcher

cd /d "%~dp0"

echo ==========================================
echo       ONCOVISTA APPLICATION LAUNCHER
echo ==========================================
echo.

set "PYTHON_EXE=%USERPROFILE%\PythonEnvs\OncoVista\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Python virtual environment not found.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend dependencies not installed.
    pause
    exit /b 1
)

where npm.cmd >nul 2>&1

if errorlevel 1 (
    echo [ERROR] npm not found.
    pause
    exit /b 1
)

echo [1/3] Starting FastAPI backend...

start "OncoVista Backend" cmd /k ""%PYTHON_EXE%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

echo Waiting for backend initialization...

set /a attempts=0

:wait_backend

curl.exe -fsS http://127.0.0.1:8000/api/health >nul 2>&1

if not errorlevel 1 goto backend_ready

set /a attempts+=1

if %attempts% GEQ 60 (
    echo [ERROR] Backend startup timed out.
    echo Check the backend terminal.
    pause
    exit /b 1
)

timeout /t 2 /nobreak >nul

goto wait_backend

:backend_ready

echo [OK] Backend ready.

echo [2/3] Starting React frontend...

start "OncoVista Frontend" /D "%~dp0frontend" cmd /k "npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort"

set /a attempts=0

:wait_frontend

curl.exe -fsS http://127.0.0.1:5173/ >nul 2>&1

if not errorlevel 1 goto frontend_ready

set /a attempts+=1

if %attempts% GEQ 30 (
    echo [ERROR] Frontend startup timed out.
    pause
    exit /b 1
)

timeout /t 2 /nobreak >nul

goto wait_frontend

:frontend_ready

echo [3/3] Opening OncoVista...

start "" "http://127.0.0.1:5173"

echo.
echo ==========================================
echo       ONCOVISTA IS RUNNING
echo ==========================================
echo.
echo Frontend: http://127.0.0.1:5173
echo Backend:  http://127.0.0.1:8000
echo API Docs: http://127.0.0.1:8000/docs
echo.
echo Keep the backend and frontend windows open.
echo.

pause
endlocal