@echo off
title AI Second Brain
set OLLAMA_MODELS=D:\Ollama\models

echo Starting Ollama...
start "" /B "D:\Ollama\ollama.exe" serve
timeout /t 3 /nobreak >nul

echo Ensuring embedding model is present...
"D:\Ollama\ollama.exe" pull nomic-embed-text

echo Starting AI Second Brain...
start "" /B "D:\Projects\Jarvis\.venv\Scripts\python.exe" "%~dp0app.py"
timeout /t 4 /nobreak >nul

start msedge --app=http://127.0.0.1:5002
echo.
echo AI Second Brain is running at http://127.0.0.1:5002
echo Close this window to keep it running, or press a key to stop.
pause >nul
