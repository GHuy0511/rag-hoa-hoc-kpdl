@echo off
chcp 65001 >nul
title RAG Hoa hoc 6-12 - Web Quiz & Multimodal RAG
set "WEB_DIR=%~dp0"
for %%I in ("%WEB_DIR%..") do set "ROOT_DIR=%%~fI"
cd /d "%WEB_DIR%"

if not exist "%ROOT_DIR%\.venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv...
    python -m venv "%ROOT_DIR%\.venv"
)

if not exist "%ROOT_DIR%\.venv\Scripts\uvicorn.exe" (
    echo [2/3] Dang cai dat thu vien tu requirements.txt...
    "%ROOT_DIR%\.venv\Scripts\pip.exe" install -r "%ROOT_DIR%\requirements.txt"
)

if not exist "%ROOT_DIR%\.env" (
    if exist "%ROOT_DIR%\.env.example" (
        copy "%ROOT_DIR%\.env.example" "%ROOT_DIR%\.env" >nul
        echo [!] Da tao file .env tu .env.example. Hay dan GEMINI_API_KEY vao .env.
    )
)

echo [3/3] Dang khoi dong Web App tai http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
"%ROOT_DIR%\.venv\Scripts\uvicorn.exe" app.web_app:app --host 127.0.0.1 --port 8000
pause
