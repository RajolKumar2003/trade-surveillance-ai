@echo off
REM One-click start on Windows: creates a virtual env on first run, then starts the dashboard.
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
if not exist .env copy .env.example .env
echo First start simulates 14 days of activity (about 10 seconds). Then open http://127.0.0.1:8000
.venv\Scripts\python -m uvicorn surveillance.api:app
