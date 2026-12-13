@echo off
chcp 65001 >nul
title RAG Hoa hoc 6-12 - Web Quiz & Multimodal RAG
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv...
    python -m venv .venv
)

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [2/3] Dang cai dat thu vien tu requirements.txt...
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [!] Da tao file .env tu .env.example. Hay dan GEMINI_API_KEY vao .env hoac tren giao dien web.
    )
)

echo [3/3] Dang khoi dong Web App tai http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\uvicorn.exe" app.web_app:app --host 127.0.0.1 --port 8000
pause
