@echo off
chcp 65001 >nul
title RAG Hoa hoc 6-12 - Che do Terminal (CLI)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [!] Chua co .venv, vui long chay run_web.bat hoac cai dat requirements.txt truoc.
    pause
    exit /b 1
)

if not exist "index\chunks.jsonl" (
    echo [*] Chua co Vector Index. Dang chay --build-index...
    ".venv\Scripts\python.exe" app\rag_chemistry.py --build-index
)

echo [*] Dang mo che do hoi dap tuong tac (--chat)...
".venv\Scripts\python.exe" app\rag_chemistry.py --chat
pause
