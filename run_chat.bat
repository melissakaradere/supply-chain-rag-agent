@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
rag-ingest
rag-chat
pause
