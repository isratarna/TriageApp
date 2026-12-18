@echo off
rem Start the live triage page. Frees port 8765 first if an old server is still running.
cd /d "%~dp0"
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }"
".venv\Scripts\python.exe" -m triage live --open
