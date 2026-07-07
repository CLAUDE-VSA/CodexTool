@echo off
set LOGFILE=setup.log

echo ========================================== >> "%LOGFILE%"
echo Setup started: %DATE% %TIME% >> "%LOGFILE%"
echo ========================================== >> "%LOGFILE%"

echo Creating virtual environment...
echo [%TIME%] Creating virtual environment... >> "%LOGFILE%"
python -m venv .venv >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo [%TIME%] ERROR: venv creation failed >> "%LOGFILE%"
    echo ERROR: venv creation failed. See %LOGFILE%.
    exit /b 1
)

echo Activating virtual environment...
echo [%TIME%] Activating virtual environment... >> "%LOGFILE%"
call .venv\Scripts\activate.bat

echo [%TIME%] Recording environment info... >> "%LOGFILE%"
echo --- Python version --- >> "%LOGFILE%"
python --version >> "%LOGFILE%" 2>&1
echo --- Pip version --- >> "%LOGFILE%"
python -m pip --version >> "%LOGFILE%" 2>&1
echo --- Interpreter path --- >> "%LOGFILE%"
where python >> "%LOGFILE%" 2>&1
echo --- Packages before install --- >> "%LOGFILE%"
python -m pip freeze >> "%LOGFILE%" 2>&1

echo Upgrading pip...
echo [%TIME%] Upgrading pip... >> "%LOGFILE%"
python -m pip install --upgrade pip >> "%LOGFILE%" 2>&1

echo Installing dependencies (verbose)...
echo [%TIME%] Installing dependencies... >> "%LOGFILE%"
python -m pip install -v -r requirements.txt >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo [%TIME%] ERROR: pip install failed >> "%LOGFILE%"
    echo ERROR: pip install failed. See %LOGFILE%.
    exit /b 1
)

echo --- Packages after install --- >> "%LOGFILE%"
python -m pip freeze >> "%LOGFILE%" 2>&1

echo [%TIME%] Setup completed successfully. >> "%LOGFILE%"
echo Done. Log written to %LOGFILE%.