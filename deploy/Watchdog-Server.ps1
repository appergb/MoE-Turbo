param(
    [string]$InstallDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$BindHost = "",
    [int]$Port = -1,
    [int]$Context = -1,
    [int]$Parallel = -1,
    [int]$MaxQueue = -1,
    [int]$Threads = -1,
    [string]$CorsOrigins = "",
    [string]$KeysFile = "",
    [string]$ContextFile = ""
)

$ErrorActionPreference = "Stop"
Set-Location $InstallDir

if (-not $KeysFile) {
    $KeysFile = Join-Path $InstallDir "config\api_keys.txt"
}
if (-not (Test-Path $KeysFile)) {
    throw "Missing API keys file: $KeysFile"
}
if (-not $ContextFile) {
    $ContextFile = Join-Path $InstallDir "config\context.txt"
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
    if ($Context -ge 0) {
        $ArgsList += @("--context", "$Context")
    } else {
        $ArgsList += @("--context-file", $ContextFile)
    }

    $ConfiguredContext = ""
    if ($Context -ge 0) {
        $ConfiguredContext = "$Context (override)"
    } elseif (Test-Path $ContextFile) {
        $Line = Get-Content -Encoding UTF8 $ContextFile |
            ForEach-Object { ($_.TrimStart([char]0xFEFF) -split "#", 2)[0].Trim() } |
            Where-Object { $_ } | Select-Object -First 1
        if ($Line) { $ConfiguredContext = $Line }
    }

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
        context_file       = $ContextFile
        configured_context = $ConfiguredContext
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
