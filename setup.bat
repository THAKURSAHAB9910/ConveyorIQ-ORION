@echo off
setlocal
echo === ConveyorIQ ORION Portable Setup ===

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.11 --version >nul 2>&1 && (set PY_CMD=py -3.11) || (
        py -3.12 --version >nul 2>&1 && (set PY_CMD=py -3.12) || (set PY_CMD=py -3)
    )
) else (
    set PY_CMD=python
)

echo Using Python: %PY_CMD%
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv. Please install Python 3.11 or 3.12 from python.org.
    exit /b 1
)

call .venv\Scripts\python.exe -m pip install --upgrade pip
call .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

echo === Running Verification Tests ===
call .venv\Scripts\python.exe -m pytest -q
if errorlevel 1 (
    echo [ERROR] Tests failed.
    exit /b 1
)

echo.
echo === Setup Complete! ===
echo Run on any video:
echo   .venv\Scripts\python.exe run.py quick --source "path\to\video.mp4"
echo Run synthetic demo:
echo   .venv\Scripts\python.exe run.py demo
endlocal
