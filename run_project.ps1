param(
    [string]$PythonExe = 'D:\Anacoda\python.exe',
    [ValidateRange(1024, 65535)][int]$ApiPort = 8000,
    [ValidateRange(1024, 65535)][int]$WebPort = 8501
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
if ($ApiPort -eq $WebPort) {
    throw 'ApiPort and WebPort must be different.'
}

$backendUrl = "http://127.0.0.1:$ApiPort"
$previousApiUrl = $env:DIABETES_API_URL
$backendProcess = $null

function Test-ProjectBackend {
    try {
        $health = Invoke-RestMethod -Uri "$backendUrl/health" -TimeoutSec 2
        return ($health.service -eq 'diabetes_multiagent' -and
                $health.model_schema_version -eq 'brfss2023-v1' -and
                $health.capabilities -contains 'chat' -and
                $health.capabilities -contains 'predict' -and
                $health.capabilities -contains 'analyze' -and
                $health.ui_languages -contains 'vi' -and
                $health.ui_languages -contains 'en')
    }
    catch {
        return $false
    }
}

function Test-ProjectDatabase {
    & $PythonExe -B -c @'
import sys
from config.settings import make_driver
try:
    with make_driver() as driver:
        driver.verify_connectivity()
except Exception:
    sys.exit(1)
'@ 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Start-ProjectDatabase {
    if (Test-ProjectDatabase) {
        Write-Host 'Neo4j is already ready.'
        return
    }
    $databaseHost = & $PythonExe -B -c "import os; from urllib.parse import urlparse; import config.settings; print(urlparse(os.environ.get('NEO4J_URI', '')).hostname or '')"
    if ($LASTEXITCODE -ne 0 -or $databaseHost -notin @('127.0.0.1', 'localhost', '::1')) {
        throw 'Cannot connect to the configured Neo4j server. Check config/.env and start that server.'
    }
    $neo4jHome = Join-Path $PSScriptRoot '.runtime\neo4j'
    $neo4jScript = Join-Path $neo4jHome 'bin\neo4j.ps1'
    if (-not (Test-Path -LiteralPath $neo4jScript)) {
        throw 'Local Neo4j is missing from .runtime/neo4j. Restore that installation or start the database configured in config/.env.'
    }
    $javaCommand = Get-Command java -ErrorAction SilentlyContinue
    $javaHome = $env:JAVA_HOME
    if (-not $javaHome -or -not (Test-Path -LiteralPath (Join-Path $javaHome 'bin\java.exe'))) {
        if (-not $javaCommand) {
            throw 'Java was not found. Set JAVA_HOME to the JDK used by the local Neo4j installation.'
        }
        $javaHome = Split-Path -Path (Split-Path -Path $javaCommand.Source -Parent) -Parent
    }
    $oldJavaHome, $oldNeo4jHome, $oldNeo4jConf = $env:JAVA_HOME, $env:NEO4J_HOME, $env:NEO4J_CONF
    $logPath = Join-Path $neo4jHome 'logs\launcher.log'
    $errorPath = Join-Path $neo4jHome 'logs\launcher-error.log'
    Write-Host 'Starting the local knowledge-graph database...'
    try {
        $env:JAVA_HOME = $javaHome
        $env:NEO4J_HOME = $neo4jHome
        $env:NEO4J_CONF = Join-Path $neo4jHome 'conf'
        $databaseProcess = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') `
            -WorkingDirectory $neo4jHome -WindowStyle Hidden -PassThru `
            -ArgumentList @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', "`"$neo4jScript`"", 'console') `
            -RedirectStandardOutput $logPath -RedirectStandardError $errorPath
    }
    finally {
        $env:JAVA_HOME, $env:NEO4J_HOME, $env:NEO4J_CONF = $oldJavaHome, $oldNeo4jHome, $oldNeo4jConf
    }
    $deadline = [DateTime]::UtcNow.AddSeconds(120)
    while (-not (Test-ProjectDatabase)) {
        $databaseProcess.Refresh()
        if ($databaseProcess.HasExited) {
            throw "Neo4j exited during startup. Check $errorPath and $logPath."
        }
        if ([DateTime]::UtcNow -gt $deadline) {
            throw "Neo4j is not ready. Check config/.env and $logPath."
        }
        Start-Sleep -Milliseconds 500
    }
    Write-Host 'Local Neo4j is ready.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $env:DIABETES_API_URL = $backendUrl
    Start-ProjectDatabase
    if (-not (Test-ProjectBackend)) {
        $existingHealth = $null
        try { $existingHealth = Invoke-RestMethod -Uri "$backendUrl/health" -TimeoutSec 2 }
        catch { }
        if ($existingHealth.service -eq 'diabetes_multiagent') {
            throw "The backend on port $ApiPort is outdated. Stop the old project with Ctrl+C, then run again; or choose -ApiPort 8001."
        }
        Write-Host 'Starting the FastAPI backend...'
        $backendProcess = Start-Process -FilePath $PythonExe -WorkingDirectory $PSScriptRoot `
            -ArgumentList @('-m', 'uvicorn', 'api.server:app', '--host', '127.0.0.1', '--port', "$ApiPort") `
            -WindowStyle Hidden -PassThru
        $deadline = [DateTime]::UtcNow.AddSeconds(90)
        while (-not (Test-ProjectBackend)) {
            $backendProcess.Refresh()
            if ($backendProcess.HasExited) {
                throw "Backend exited before becoming ready. Check dependencies and port $ApiPort. Run manually: & '$PythonExe' -m uvicorn api.server:app --host 127.0.0.1 --port $ApiPort"
            }
            if ([DateTime]::UtcNow -gt $deadline) {
                throw "Backend startup timed out on $backendUrl."
            }
            Start-Sleep -Milliseconds 300
        }
    }
    Write-Host "Web: http://127.0.0.1:$WebPort"
    Write-Host "API documentation: $backendUrl/docs"
    Write-Host 'Knowledge graph: http://127.0.0.1:7474'
    Write-Host 'Press Ctrl+C in this terminal to stop the project.'
    & $PythonExe -m streamlit run 'ui/app.py' --server.address 127.0.0.1 --server.port $WebPort
    if ($LASTEXITCODE -ne 0) {
        throw "Streamlit exited with code $LASTEXITCODE."
    }
}
finally {
    # Stop only the backend started by this script; leave an existing server alone.
    if ($null -ne $backendProcess -and -not $backendProcess.HasExited) {
        Stop-Process -Id $backendProcess.Id -ErrorAction SilentlyContinue
    }
    $env:DIABETES_API_URL = $previousApiUrl
    Pop-Location
}
