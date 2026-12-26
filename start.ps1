# NIDS Sentinel - Windows start script
# Usage (from the project root):
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
# Optional switches:
#   -BackendOnly   start only the FastAPI backend (serves the built UI on port 8000)
#   -NoBrowser     do not open the browser automatically
[CmdletBinding()]
param(
    [switch]$BackendOnly,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Fail([string]$Message) {
    Write-Host ""
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Fail "Python virtual environment not found. Run setup.ps1 first: powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1"
}
if (-not (Test-Path (Join-Path $Root ".env"))) {
    Write-Host "WARNING: .env not found. Sessions will use an ephemeral secret and expire on restart. Run setup.ps1 to create .env." -ForegroundColor Yellow
}

function Test-Health([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$backendProcess = $null
$frontendProcess = $null

try {
    # ------------------------------------------------------------- backend
    $healthUrl = "http://127.0.0.1:8000/api/v1/health"
    if (Test-Health $healthUrl) {
        Write-Host "Backend is already running on http://127.0.0.1:8000"
    } else {
        Write-Host "Starting backend on http://127.0.0.1:8000 ..."
        $backendOut = Join-Path $Root "data\backend.log"
        $backendErr = Join-Path $Root "data\backend.err.log"
        $backendProcess = Start-Process -FilePath $venvPython `
            -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000") `
            -WorkingDirectory (Join-Path $Root "backend") `
            -RedirectStandardOutput $backendOut -RedirectStandardError $backendErr -PassThru
        $deadline = (Get-Date).AddSeconds(40)
        $healthy = $false
        while ((Get-Date) -lt $deadline) {
            if ($backendProcess.HasExited) {
                Fail "Backend exited early. See $backendErr for details."
            }
            if (Test-Health $healthUrl) {
                $healthy = $true
                break
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $healthy) {
            Fail "Backend did not become healthy in time. See $backendErr for details."
        }
        Write-Host "Backend is healthy."
    }

    # ------------------------------------------------------------ frontend
    $frontendUrl = "http://127.0.0.1:5173"
    if (-not $BackendOnly) {
        $frontendDir = Join-Path $Root "frontend"
        if (-not (Test-Path (Join-Path $frontendDir "node_modules"))) {
            Fail "frontend/node_modules not found. Run setup.ps1 first."
        }
        if (Test-Health $frontendUrl) {
            Write-Host "Frontend dev server is already running on $frontendUrl"
        } else {
            Write-Host "Starting frontend dev server on $frontendUrl ..."
            $frontendOut = Join-Path $Root "data\frontend.log"
            $frontendErr = Join-Path $Root "data\frontend.err.log"
            $frontendProcess = Start-Process -FilePath "cmd.exe" `
                -ArgumentList @("/c", "npm run dev") `
                -WorkingDirectory $frontendDir `
                -RedirectStandardOutput $frontendOut -RedirectStandardError $frontendErr -PassThru
            $deadline = (Get-Date).AddSeconds(40)
            $up = $false
            while ((Get-Date) -lt $deadline) {
                if (Test-Health $frontendUrl) {
                    $up = $true
                    break
                }
                Start-Sleep -Milliseconds 500
            }
            if (-not $up) {
                Write-Host "WARNING: frontend dev server did not respond in time. See $frontendErr." -ForegroundColor Yellow
            } else {
                Write-Host "Frontend dev server is ready."
            }
        }
    }

    Write-Host ""
    Write-Host "NIDS Sentinel is running." -ForegroundColor Green
    Write-Host "  UI (dev server):      $frontendUrl"
    Write-Host "  UI (served by API):   http://127.0.0.1:8000"
    Write-Host "  API base:             http://127.0.0.1:8000/api/v1"
    Write-Host "  API documentation:    http://127.0.0.1:8000/docs"
    Write-Host "  Backend log:          data\backend.log / data\backend.err.log"
    Write-Host ""
    Write-Host "On first visit create the administrator account in the browser."
    Write-Host "Press Ctrl+C in this window to stop the services."
    Write-Host ""

    if (-not $NoBrowser) {
        try {
            Start-Process $frontendUrl | Out-Null
        } catch {
            # Browser launch is best-effort only.
        }
    }

    while ($true) {
        Start-Sleep -Seconds 1
        if ($backendProcess -and $backendProcess.HasExited) {
            Write-Host "Backend process stopped." -ForegroundColor Yellow
            break
        }
    }
} finally {
    Write-Host ""
    Write-Host "Stopping services started by this window ..."
    if ($frontendProcess -and -not $frontendProcess.HasExited) {
        & taskkill /PID $frontendProcess.Id /T /F *> $null
    }
    if ($backendProcess -and -not $backendProcess.HasExited) {
        Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Stopped."
}
