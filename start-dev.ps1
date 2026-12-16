<#
.SYNOPSIS
    Validates prerequisites and starts the PCOL (Orbital Impact) backend and frontend servers on Windows.

.DESCRIPTION
    Detects a real Python 3.11+ interpreter (avoiding the Windows Store App Execution Alias stub),
    verifies or bootstraps the isolated backend virtual environment under backend\.venv,
    ensures python, pip, uvicorn, and pytest all resolve to that virtual environment,
    validates Node.js 20+, npm, frontend\.env, and frontend\node_modules,
    starts FastAPI (port 8000) and Vite (port 5173), and verifies both health endpoints.

.PARAMETER CheckOnly
    Run environment and interpreter diagnostics without modifying files or starting servers.

.PARAMETER InstallMissing
    Create backend\.venv (if absent), install Python requirements + pytest, copy frontend\.env from
    .env.example if missing, and run npm install in frontend if node_modules is absent.

.PARAMETER Detached
    Start both servers in the background and exit once health checks succeed instead of waiting.

.PARAMETER OpenBrowser
    Open http://localhost:5173 in the default browser after both servers pass health checks.
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$InstallMissing,
    [switch]$Detached,
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $RepoRoot 'backend'
$FrontendDir = Join-Path $RepoRoot 'frontend'
$VenvDir = Join-Path $BackendDir '.venv'
$VenvScripts = Join-Path $VenvDir 'Scripts'
$VenvPython = Join-Path $VenvScripts 'python.exe'

function Write-Step([string]$Message) {
    Write-Host "[PCOL] $Message" -ForegroundColor Cyan
}

function Write-Ok([string]$Message) {
    Write-Host "  [OK] $Message" -ForegroundColor Green
}

function Write-WarnLine([string]$Message) {
    Write-Host "  [WARN] $Message" -ForegroundColor Yellow
}

function Test-IsStoreStub([string]$ExecutablePath) {
    if ([string]::IsNullOrWhiteSpace($ExecutablePath)) { return $true }
    return ($ExecutablePath -match '(?i)\\WindowsApps\\python(3(\.\d+)?)?\.exe$')
}

function Test-PythonCandidate {
    param(
        [string]$Executable,
        [string[]]$PrefixArgs = @()
    )

    try {
        $probe = "import json, sys; print(json.dumps({'major': sys.version_info.major, 'minor': sys.version_info.minor, 'micro': sys.version_info.micro, 'executable': sys.executable, 'prefix': sys.prefix}))"
        if ($PrefixArgs.Count -gt 0) {
            $raw = & $Executable @PrefixArgs -c $probe 2>$null
        }
        else {
            $raw = & $Executable -c $probe 2>$null
        }
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($raw)) {
            return $null
        }
        $info = $raw | ConvertFrom-Json
        if (Test-IsStoreStub $info.executable) {
            return $null
        }
        if ($info.major -gt 3 -or ($info.major -eq 3 -and $info.minor -ge 11)) {
            return [PSCustomObject]@{
                Command        = $Executable
                PrefixArgs     = $PrefixArgs
                ExecutablePath = $info.executable
                Version        = "$($info.major).$($info.minor).$($info.micro)"
            }
        }
    }
    catch {
        return $null
    }
    return $null
}

function Resolve-BasePython {
    $detectedAlias = $false
    foreach ($cmdName in @('python', 'python3')) {
        $cmds = Get-Command $cmdName -All -ErrorAction SilentlyContinue
        foreach ($cmd in $cmds) {
            if (Test-IsStoreStub $cmd.Source) {
                $detectedAlias = $true
            }
        }
    }
    if ($detectedAlias) {
        Write-WarnLine "Detected Microsoft Store python.exe alias in WindowsApps; ignoring alias and resolving real Python."
    }

    # 1. Windows Python Launcher (`py`)
    $pyCmd = Get-Command 'py' -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($pyArg in @('-3', '-3.14', '-3.13', '-3.12', '-3.11')) {
            $res = Test-PythonCandidate -Executable $pyCmd.Source -PrefixArgs @($pyArg)
            if ($res) { return $res }
        }
    }

    # 2. Non-WindowsApps entries in PATH
    foreach ($cmdName in @('python', 'python3')) {
        $cmds = Get-Command $cmdName -All -ErrorAction SilentlyContinue
        foreach ($cmd in $cmds) {
            if ($cmd.CommandType -eq 'Application' -and -not (Test-IsStoreStub $cmd.Source)) {
                $res = Test-PythonCandidate -Executable $cmd.Source
                if ($res) { return $res }
            }
        }
    }

    # 3. Standard per-user / system install directories
    $searchPatterns = @(
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
        "$env:ProgramFiles\Python3*\python.exe",
        "C:\Python3*\python.exe"
    )
    foreach ($pattern in $searchPatterns) {
        $foundItems = Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        foreach ($item in $foundItems) {
            $res = Test-PythonCandidate -Executable $item.FullName
            if ($res) { return $res }
        }
    }

    return $null
}

function Test-PortInUse([int]$Port) {
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $async = $tcp.BeginConnect('127.0.0.1', $Port, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(250, $false)
        if ($connected -and $tcp.Connected) {
            $tcp.EndConnect($async)
            $tcp.Close()
            return $true
        }
        $tcp.Close()
    }
    catch {
        return $false
    }
    return $false
}

Write-Step "Checking Windows Python & Node.js environment..."

$BasePython = Resolve-BasePython
if (-not $BasePython) {
    throw @"
No usable Python >= 3.11 interpreter was found (bare 'python' resolves only to the Microsoft Store alias).
Install Python 3.11+ from https://www.python.org/downloads/windows/ (check 'Add python.exe to PATH' or install the py launcher),
or disable the 'App execution aliases' for python.exe/python3.exe in Windows Settings -> Apps -> Advanced app settings.
"@
}
Write-Ok "Base Python: $($BasePython.Version) at $($BasePython.ExecutablePath)"

# Verify or bootstrap backend\.venv
if (-not (Test-Path $VenvPython)) {
    if ($CheckOnly -or -not $InstallMissing) {
        throw "Backend virtual environment missing at '$VenvPython'. Re-run with -InstallMissing or create it manually via: py -3 -m venv backend\.venv"
    }
    Write-Step "Creating isolated virtual environment at backend\.venv..."
    & $BasePython.ExecutablePath -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment at $VenvDir."
    }
}

$VenvCheckScript = "import json, pathlib, importlib.util, sys; vd=pathlib.Path(sys.argv[1]).resolve(); pr=pathlib.Path(sys.prefix).resolve(); ex=pathlib.Path(sys.executable).resolve(); mp=lambda n: (lambda s: str(pathlib.Path(s.origin).resolve()) if s and s.origin else None)(importlib.util.find_spec(n)); print(json.dumps({'version': f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}', 'in_venv': pr==vd, 'prefix': str(pr), 'executable': str(ex), 'pip': mp('pip'), 'uvicorn': mp('uvicorn'), 'pytest': mp('pytest')}))"

$venvJsonRaw = & $VenvPython -c $VenvCheckScript $VenvDir 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Failed to inspect backend virtual environment at '$VenvPython': $venvJsonRaw"
}
$VenvInfo = $venvJsonRaw | ConvertFrom-Json
if (-not $VenvInfo.in_venv) {
    throw "Interpreter mismatch: '$VenvPython' reported sys.prefix='$($VenvInfo.prefix)' instead of '$VenvDir'."
}

$ResolvedVenvRoot = (Resolve-Path $VenvDir).Path.ToLowerInvariant()
foreach ($toolProp in @('pip', 'uvicorn', 'pytest')) {
    $modLoc = $VenvInfo.$toolProp
    if (-not $modLoc) {
        if ($InstallMissing -and -not $CheckOnly) {
            Write-Step "Installing backend requirements and pytest into backend\.venv..."
            & $VenvPython -m pip install --upgrade pip
            & $VenvPython -m pip install -r (Join-Path $BackendDir 'requirements.txt') pytest
            if ($LASTEXITCODE -ne 0) {
                throw "pip install failed inside backend\.venv."
            }
            $venvJsonRaw = & $VenvPython -c $VenvCheckScript $VenvDir
            $VenvInfo = $venvJsonRaw | ConvertFrom-Json
            $modLoc = $VenvInfo.$toolProp
        }
    }
    if ($toolProp -in @('pip', 'uvicorn') -and (-not $modLoc -or -not $modLoc.ToLowerInvariant().StartsWith($ResolvedVenvRoot))) {
        throw "Tool '$toolProp' is missing or outside backend\.venv ($modLoc). Run: backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt"
    }
}

Write-Ok "Venv Python: $($VenvInfo.version) ($($VenvInfo.executable))"
Write-Ok "Venv pip:    $($VenvInfo.pip)"
Write-Ok "Venv uvicorn:$($VenvInfo.uvicorn)"
if ($VenvInfo.pytest -and $VenvInfo.pytest.ToLowerInvariant().StartsWith($ResolvedVenvRoot)) {
    Write-Ok "Venv pytest: $($VenvInfo.pytest)"
}
else {
    Write-WarnLine "pytest is not installed in backend\.venv (run 'backend\.venv\Scripts\pip install pytest' before running tests)."
}

# Validate Node.js >= 20 and npm
$NodeCmd = Get-Command 'node' -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
    throw "Node.js >= 20 was not found on PATH."
}
$NodeVersionRaw = (& $NodeCmd.Source -v).Trim()
if ($NodeVersionRaw -notmatch '^v(\d+)\.') {
    throw "Could not parse Node.js version: '$NodeVersionRaw'."
}
$NodeMajor = [int]$Matches[1]
if ($NodeMajor -lt 20) {
    throw "Node.js $NodeVersionRaw is below the required v20+."
}

$NpmCmd = Get-Command 'npm.cmd' -ErrorAction SilentlyContinue
if (-not $NpmCmd) {
    $NpmCmd = Get-Command 'npm' -ErrorAction SilentlyContinue
}
if (-not $NpmCmd) {
    throw "npm was not found on PATH."
}
$NpmVersion = (& $NpmCmd.Source -v).Trim()
Write-Ok "Node.js $NodeVersionRaw / npm $NpmVersion"

# Frontend .env and node_modules check
$FrontendEnv = Join-Path $FrontendDir '.env'
$FrontendEnvExample = Join-Path $FrontendDir '.env.example'
if (-not (Test-Path $FrontendEnv)) {
    if (Test-Path $FrontendEnvExample) {
        if (-not $CheckOnly) {
            Copy-Item $FrontendEnvExample $FrontendEnv
            Write-Ok "Created frontend\.env from frontend\.env.example"
        }
        else {
            Write-WarnLine "frontend\.env does not exist yet (will be copied from .env.example on launch)."
        }
    }
    else {
        Write-WarnLine "Neither frontend\.env nor frontend\.env.example exists."
    }
}
else {
    Write-Ok "frontend\.env present"
}

$NodeModulesDir = Join-Path $FrontendDir 'node_modules'
if (-not (Test-Path $NodeModulesDir)) {
    if ($InstallMissing -and -not $CheckOnly) {
        Write-Step "Installing frontend npm dependencies..."
        Push-Location $FrontendDir
        try {
            & $NpmCmd.Source install
            if ($LASTEXITCODE -ne 0) {
                throw "npm install failed in $FrontendDir."
            }
        }
        finally {
            Pop-Location
        }
    }
    else {
        throw "frontend\node_modules is missing. Run 'cd frontend; npm install' or pass -InstallMissing."
    }
}
Write-Ok "frontend\node_modules present"

if ($CheckOnly) {
    Write-Step "Testing backend.main import & XGBoost model loading via backend\.venv..."
    Push-Location $RepoRoot
    try {
        & $VenvPython -c "import backend.main; print('backend.main loaded successfully')"
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to import backend.main inside backend\.venv."
        }
    }
    finally {
        Pop-Location
    }
    Write-Ok "All environment checks passed."
    exit 0
}

# Port availability check
if (Test-PortInUse 8000) {
    throw "Port 8000 is already in use. Stop the existing process on port 8000 before starting PCOL."
}
if (Test-PortInUse 5173) {
    throw "Port 5173 is already in use. Stop the existing process on port 5173 before starting PCOL."
}

$BackendOutLog = Join-Path $env:TEMP 'pcol-backend.out.log'
$BackendErrLog = Join-Path $env:TEMP 'pcol-backend.err.log'
$FrontendOutLog = Join-Path $env:TEMP 'pcol-frontend.out.log'
$FrontendErrLog = Join-Path $env:TEMP 'pcol-frontend.err.log'

$BackendProc = $null
$FrontendProc = $null
$StartupSucceeded = $false

function Stop-DevProcesses {
    foreach ($proc in @($FrontendProc, $BackendProc)) {
        if ($proc -and -not $proc.HasExited) {
            try {
                & taskkill.exe /PID $proc.Id /T /F 2>$null | Out-Null
            }
            catch {
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

try {
    Write-Step "Starting FastAPI backend on http://127.0.0.1:8000 ..."
    $BackendProc = Start-Process -FilePath $VenvPython `
        -ArgumentList @('-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000', '--app-dir', 'backend') `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $BackendOutLog `
        -RedirectStandardError $BackendErrLog `
        -PassThru `
        -WindowStyle Hidden

    $BackendReady = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($BackendProc.HasExited) {
            $errTail = if (Test-Path $BackendErrLog) { (Get-Content $BackendErrLog -Tail 25) -join "`n" } else { '' }
            throw "Backend process exited prematurely with code $($BackendProc.ExitCode).`n$errTail"
        }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2
            if ($health.status -eq 'ok') {
                $BackendReady = $true
                break
            }
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $BackendReady) {
        $errTail = if (Test-Path $BackendErrLog) { (Get-Content $BackendErrLog -Tail 25) -join "`n" } else { '' }
        throw "Backend failed to answer /api/health within 30 seconds.`n$errTail"
    }
    Write-Ok "Backend healthy (status=$($health.status), sph_rows=$($health.row_count), accuracy=$([math]::Round($health.validation_metrics.validation_accuracy * 100, 2))%)"

    Write-Step "Starting Vite frontend on http://localhost:5173 ..."
    $FrontendProc = Start-Process -FilePath $NpmCmd.Source `
        -ArgumentList @('run', 'dev', '--', '--host', '127.0.0.1', '--port', '5173') `
        -WorkingDirectory $FrontendDir `
        -RedirectStandardOutput $FrontendOutLog `
        -RedirectStandardError $FrontendErrLog `
        -PassThru `
        -WindowStyle Hidden

    $FrontendReady = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($FrontendProc.HasExited) {
            $errTail = if (Test-Path $FrontendErrLog) { (Get-Content $FrontendErrLog -Tail 25) -join "`n" } else { '' }
            throw "Frontend process exited prematurely with code $($FrontendProc.ExitCode).`n$errTail"
        }
        try {
            $resp = Invoke-WebRequest -Uri 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $FrontendReady = $true
                break
            }
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $FrontendReady) {
        $errTail = if (Test-Path $FrontendErrLog) { (Get-Content $FrontendErrLog -Tail 25) -join "`n" } else { '' }
        throw "Frontend failed to respond on port 5173 within 30 seconds.`n$errTail"
    }
    Write-Ok "Frontend serving at http://localhost:5173/"

    Write-Host ""
    Write-Host "PCOL (Orbital Impact) is running:" -ForegroundColor Green
    Write-Host "  Frontend:     http://localhost:5173"
    Write-Host "  Backend API:  http://127.0.0.1:8000/api/health"
    Write-Host "  Swagger Docs: http://127.0.0.1:8000/docs"
    Write-Host "  Logs:         $env:TEMP\pcol-*.log"
    Write-Host ""

    if ($OpenBrowser) {
        Start-Process 'http://localhost:5173/'
    }

    if ($Detached) {
        $StartupSucceeded = $true
        Write-Step "Detached mode enabled: backend PID $($BackendProc.Id), frontend PID $($FrontendProc.Id)."
        return
    }

    Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow
    while (-not $BackendProc.HasExited -and -not $FrontendProc.HasExited) {
        Start-Sleep -Seconds 1
    }

    if ($BackendProc.HasExited) {
        throw "Backend process terminated unexpectedly (exit code $($BackendProc.ExitCode)). See $BackendErrLog"
    }
    if ($FrontendProc.HasExited) {
        throw "Frontend process terminated unexpectedly (exit code $($FrontendProc.ExitCode)). See $FrontendErrLog"
    }
}
finally {
    if (-not ($Detached -and $StartupSucceeded)) {
        Stop-DevProcesses
    }
}
