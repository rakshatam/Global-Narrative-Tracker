# Local non-Docker launcher for Global Narrative Tracker (Windows)
param(
    [ValidateSet("nano", "balanced")]
    [string]$Profile = "balanced",
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $PythonExe) {
    if (Test-Path "$RootDir\.venv\Scripts\python.exe") {
        $PythonExe = "$RootDir\.venv\Scripts\python.exe"
    } elseif (Test-Path "C:\Python310\python.exe") {
        $PythonExe = "C:\Python310\python.exe"
    } else {
        $PythonExe = "python"
    }
}

$env:DATA_DIR = "$RootDir\backend\data"
$env:MODEL_CACHE_DIR = "$RootDir\backend\ml_cache"
$env:ML_PROFILE = $Profile
$env:ORT_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:BACKEND_URL = "http://127.0.0.1:8000"

Write-Host "Starting Backend ($Profile profile) via $PythonExe..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1" `
    -WorkingDirectory "$RootDir\backend" `
    -PassThru

try {
    Write-Host "Starting Next.js Frontend on http://localhost:3000 ..." -ForegroundColor Green
    Push-Location "$RootDir\frontend"
    npm run dev
} finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping Backend..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force
    }
}
