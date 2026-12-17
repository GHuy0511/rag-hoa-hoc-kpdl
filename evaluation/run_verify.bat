@echo off
chcp 65001 >nul
title Kiem chung, Ghi do va Thu thap Minh chung 9 Nhiem vu RAG Hoa hoc 6-12
set "EVAL_DIR=%~dp0"
for %%I in ("%EVAL_DIR%..") do set "ROOT_DIR=%%~fI"
cd /d "%ROOT_DIR%"

echo [1/3] Kiem tra offline du lieu NFC, anh, metadata, ChromaDB va bao mat API Key...
"%ROOT_DIR%\.venv\Scripts\python.exe" "%EVAL_DIR%verify_system.py"
echo.
echo [2/3] Ghi do thuc nghiem (do tre ms, bo loc metadata, SHA-256) va xuat 3 bieu do PNG...
"%ROOT_DIR%\.venv\Scripts\python.exe" "%EVAL_DIR%record_measurements_and_charts.py"
echo.
echo [3/3] Kiem chung End-to-End 9 nhiem vu tren server http://127.0.0.1:8000 (can bat web\run_web.bat truoc)...
"%ROOT_DIR%\.venv\Scripts\python.exe" "%EVAL_DIR%verify_all_9_tasks.py"
echo.
echo Ho so minh chung (Anh PNG, CSV ghi do, Log SHA-256, De thi Word/PDF) da luu tai: evaluation\evidence\
pause
