@echo off
cd /d "%~dp0"
echo === 1/4 Checking Python ===
python --version || (echo Python not found. Install it from https://www.python.org & pause & exit /b 1)
if not exist .venv (
  echo === 2/4 Creating virtual environment ===
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo === 3/4 Installing packages (first run can take a few minutes) ===
python -m pip install --upgrade pip -q
pip install -e ".[dev]" -q
if not exist .env copy .env.example .env >nul
echo === 4/4 Running tests ===
pytest -v
echo.
echo Done. Add your ANTHROPIC_API_KEY to .env, then run run_chat.bat
pause
