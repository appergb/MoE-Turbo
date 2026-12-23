param(
    [string]$InstallDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8051,
    [int]$Context = 262144,
    [int]$Parallel = 1,
    [int]$MaxQueue = 64,
    [int]$Threads = 24,
    [string]$CorsOrigins = "*",
    [string]$KeysFile = ""
)

$ErrorActionPreference = "Stop"
Set-Location $InstallDir

if (-not $KeysFile) {
    $KeysFile = Join-Path $InstallDir "config\api_keys.txt"
}
if (-not (Test-Path $KeysFile)) {
    throw "Missing API keys file: $KeysFile"
}

$PythonExe = Join-Path $InstallDir "python\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python.exe"
}

$RuntimeDir = Join-Path $InstallDir "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$LogFile = Join-Path $RuntimeDir "server.log"
$PrevLog = Join-Path $RuntimeDir "server.previous.log"
$WatchdogState = Join-Path $RuntimeDir "watchdog.json"
$StopFlag = Join-Path $RuntimeDir "watchdog.stop"
if (Test-Path $StopFlag) { Remove-Item -Force $StopFlag }

while ($true) {
    if (Test-Path $StopFlag) {
        Remove-Item -Force $StopFlag -ErrorAction SilentlyContinue
        break
    }

    if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 64MB)) {
        Move-Item -Force $LogFile $PrevLog
    }

    $ArgsList = @("-B", "-E", "-s", "-X", "utf8", "-u", (Join-Path $InstallDir "serve.py"))
    if ($BindHost) { $ArgsList += @("--host", $BindHost) }
    if ($Port -ge 0) { $ArgsList += @("--port", "$Port") }
    if ($KeysFile) { $ArgsList += @("--api-keys-file", $KeysFile) }
    if ($Parallel -ge 1) { $ArgsList += @("--parallel", "$Parallel") }
    if ($MaxQueue -ge 0) { $ArgsList += @("--max-queue", "$MaxQueue") }
    if ($Threads -ge 0) { $ArgsList += @("--threads", "$Threads") }
    if ($CorsOrigins) { $ArgsList += @("--cors-origins", $CorsOrigins) }
    $ArgsList += @("--context", "$Context")
    $ArgsList += "--warm"

    $StartedAt = (Get-Date).ToString("o")
    $Proc = Start-Process -FilePath $PythonExe `
        -ArgumentList $ArgsList `
        -WorkingDirectory $InstallDir `
        -NoNewWindow `
        -PassThru `
        -RedirectStandardOutput $LogFile `
        -RedirectStandardError (Join-Path $RuntimeDir "server.err.log")

    $WatchdogPayload = @{
        watchdog_pid       = $PID
        server_pid         = $Proc.Id
        bind_host          = $BindHost
        port               = $Port
        started_at         = $StartedAt
        keys_file          = $KeysFile
        context            = $Context
    } | ConvertTo-Json
    [System.IO.File]::WriteAllText(
        $WatchdogState,
        $WatchdogPayload,
        [System.Text.UTF8Encoding]::new($false)
    )

    $Proc.WaitForExit()
    if (Test-Path $StopFlag) {
        Remove-Item -Force $StopFlag -ErrorAction SilentlyContinue
        break
    }
    Start-Sleep -Seconds 3
}
