@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
streamlit run src\rag_agent\app.py --server.headless true --browser.gatherUsageStats false
pause
