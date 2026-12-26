@echo off
REM Run from the project root (rice-leaf-disease-ai). Requires Python 3.11 (py launcher) and Node.js 18+.
py -3.11 -m venv .venv || (echo Python 3.11 not found. Install it from python.org & exit /b 1)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cd frontend && call npm install && cd ..
echo.
echo Setup finished. Next: put the dataset in data\raw, then run train_all.bat
