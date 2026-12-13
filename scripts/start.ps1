# scripts/start.ps1 — Launch the SONAR web frontend development server

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $Root "frontend")

try {
    npm run dev
} finally {
    Pop-Location
}
