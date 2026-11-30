@echo off
cd /d "%~dp0"

set "PY=python"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "..\venv\Scripts\python.exe" set "PY=..\venv\Scripts\python.exe"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"

echo Using Python: %PY%
"%PY%" -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Streamlit not found. Installing streamlit now...
    "%PY%" -m pip install streamlit
)

echo Launching Activated Carbon Adsorption Predictor...
"%PY%" -m streamlit run app.py
pause