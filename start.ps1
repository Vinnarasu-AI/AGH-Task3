# Launch Open-Source Real-Time STT Benchmark Lab (Windows PowerShell)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

Write-Host "Starting Python FastAPI + WebSocket backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$Backend = Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $Root -PassThru

try {
    Write-Host "Starting Vite React frontend on http://localhost:5173 ..." -ForegroundColor Cyan
    Push-Location (Join-Path $Root "frontend")
    npm run dev
}
finally {
    if ($Backend -and -not $Backend.HasExited) {
        Write-Host "Stopping backend..." -ForegroundColor Yellow
        Stop-Process -Id $Backend.Id -Force
    }
    Pop-Location -ErrorAction SilentlyContinue
}
