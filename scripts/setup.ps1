# scripts/setup.ps1 — Set up local Python editable package and verify frontend dependencies on Windows PowerShell

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root

try {
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        Write-Error "Python virtual environment not found at .venv\. Create one with: python -m venv .venv"
    }

    Write-Host "Installing acoustic_snn package in editable mode..."
    & .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .\snn

    if (Test-Path "frontend\package.json") {
        if (-not (Test-Path "frontend\node_modules")) {
            Write-Host "Installing frontend dependencies..."
            Push-Location frontend
            npm ci
            Pop-Location
        } else {
            Write-Host "Frontend node_modules already present."
        }
    }

    Write-Host "Setup complete."
} finally {
    Pop-Location
}
