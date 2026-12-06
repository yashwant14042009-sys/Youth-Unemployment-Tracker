$ErrorActionPreference = 'Stop'
$ProjectDir = $PSScriptRoot
$Port = 8001
$HealthUrl = "http://127.0.0.1:$Port/api/health"
Set-Location -LiteralPath $ProjectDir

function Test-YcpServer {
    try {
        $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
        return ($health.status -eq 'ok' -and $health.PSObject.Properties.Name -contains 'ai_models_loaded')
    } catch {
        return $false
    }
}

if (-not (Test-YcpServer)) {
    $LocalPython = Join-Path $ProjectDir '.venv\Scripts\python.exe'
    $Python = if (Test-Path -LiteralPath $LocalPython) { $LocalPython } else { 'python' }
    $env:PORT = "$Port"
    $env:YCP_PORT = "$Port"
    $env:YCP_HOST = '127.0.0.1'
    Start-Process -FilePath $Python -ArgumentList 'main.py' -WorkingDirectory $ProjectDir -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $ProjectDir 'backend.log') `
        -RedirectStandardError (Join-Path $ProjectDir 'backend-error.log')

    $Ready = $false
    for ($Attempt = 0; $Attempt -lt 45; $Attempt++) {
        Start-Sleep -Seconds 1
        if (Test-YcpServer) { $Ready = $true; break }
    }
    if (-not $Ready) {
        Write-Host 'The backend did not become ready. Check backend-error.log and requirements.txt.' -ForegroundColor Red
        exit 1
    }
}

$Url = "http://127.0.0.1:$Port/"
$ChromeCandidates = @(
    (Join-Path $env:ProgramFiles 'Google\Chrome\Application\chrome.exe'),
    (Join-Path ${env:ProgramFiles(x86)} 'Google\Chrome\Application\chrome.exe'),
    (Join-Path $env:LOCALAPPDATA 'Google\Chrome\Application\chrome.exe')
)
$Chrome = $ChromeCandidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if ($Chrome) { Start-Process -FilePath $Chrome -ArgumentList $Url }
else { Start-Process $Url }
Write-Host "Youth Career Platform is ready at $Url"
