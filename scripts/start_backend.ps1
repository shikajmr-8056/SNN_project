# scripts/start_backend.ps1 - Start the Python acoustic monitoring backend (laptop mic + SNN + WebSocket)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root

try {
    & .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8765
} finally {
    Pop-Location
}
