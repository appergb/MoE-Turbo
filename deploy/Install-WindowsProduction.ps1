#Requires -RunAsAdministrator
param(
    [string]$InstallDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$BindHost = "",
    [int]$Port = -1,
    [int]$Context = -1,
    [int]$Parallel = -1,
    [int]$MaxQueue = -1,
    [int]$Threads = -1,
    [string]$InitialTenant = "primary",
    [switch]$EnableOpenSSH = $true,
    [switch]$OpenLanPort = $false
)

$ErrorActionPreference = "Stop"
Set-Location $InstallDir

$ConfigPath = Join-Path $InstallDir "config.md"
if (-not (Test-Path $ConfigPath)) {
    throw "Missing versioned runtime configuration: $ConfigPath"
}
$ConfigText = [System.IO.File]::ReadAllText($ConfigPath, [System.Text.Encoding]::UTF8)
$ConfigMatch = [regex]::Match($ConfigText, '(?s)```json\s*(.*?)\s*```')
if (-not $ConfigMatch.Success) {
    throw "config.md does not contain a JSON configuration block"
}
$RuntimeConfig = $ConfigMatch.Groups[1].Value | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace($BindHost)) { $BindHost = [string]$RuntimeConfig.server.host }
if ($Port -lt 0) { $Port = [int]$RuntimeConfig.server.port }
Write-Host "=== [1/6] Hardening Windows Power & Memory Settings for 24x7 RTX 4070 Production ===" -ForegroundColor Cyan

# Disable AC sleep/hibernate so the server never drops offline during idle hours
powercfg /change standby-timeout-ac 0 | Out-Null
powercfg /change hibernate-timeout-ac 0 | Out-Null
powercfg /change disk-timeout-ac 0 | Out-Null
powercfg /change monitor-timeout-ac 15 | Out-Null
# Prevent Wi-Fi / Ethernet adapter power-saving sleep on AC power
powercfg -setacvalueindex SCHEME_CURRENT 19cbb8fa-5279-450e-9fac-8a3d5fedd0c1 12bbebe6-58d6-4636-95bb-3217ef867c1a 0 2>$null
powercfg -setactive SCHEME_CURRENT 2>$null
Write-Host "  + AC Standby & Hibernate disabled; network adapter power-saving set to Maximum Performance."

# Check pagefile capacity for 1M q8_0 KV cache (11 GiB WDDM HOST_NUMA pinned pool on 32 GB DDR5)
$PageFiles = Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue
if ($PageFiles) {
    $TotalAllocatedMB = ($PageFiles | Measure-Object -Property AllocatedBaseSize -Sum).Sum
    Write-Host ("  + Active Windows Pagefile: {0:N1} GiB" -f ($TotalAllocatedMB / 1024.0))
    if ($TotalAllocatedMB -lt 24576) {
        Write-Warning "Recommended virtual memory pagefile >= 32 GB on 32 GB RAM hosts for full 1,048,576 context."
    }
}

Write-Host "=== [2/6] Configuring OpenSSH & Windows Defender Firewall ===" -ForegroundColor Cyan
if ($EnableOpenSSH) {
    $SshSvc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if ($SshSvc) {
        Set-Service -Name sshd -StartupType Automatic
        if ($SshSvc.Status -ne "Running") { Start-Service sshd }
        New-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -DisplayName "Qwen4 OpenSSH Management (LAN)" `
            -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 `
            -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null
        Write-Host "  + OpenSSH Server (TCP 22) enabled and allowed on Private LAN."
    } else {
        Write-Warning "OpenSSH Server (sshd) service not installed. Run: Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0"
    }
}

if ($OpenLanPort -and $BindHost -eq "0.0.0.0") {
    New-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -DisplayName "Qwen4 Responses API (TCP $Port)" `
        -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort $Port `
        -Profile Private,Domain -ErrorAction SilentlyContinue | Out-Null
    Write-Host "  + Opened TCP $Port on Private/Domain firewall profile."
} else {
    Remove-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -ErrorAction SilentlyContinue
    Write-Host "  + Inference engine locked to $BindHost`:$Port (expose externally via HTTPS reverse proxy or Cloudflare Tunnel)."
}

Write-Host "=== [3/6] Initializing Tenant API Key Vault & NTFS Permissions ===" -ForegroundColor Cyan
$ConfigDir = Join-Path $InstallDir "config"
New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
$KeysFile = Join-Path $ConfigDir "api_keys.txt"
$ContextFile = Join-Path $ConfigDir "context.txt"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if (-not (Test-Path $ContextFile)) {
    $InitCtx = if ($Context -ge 0) { "$Context" } else { "$($RuntimeConfig.model.context_default)" }
    $CtxTemplate = @(
        "# Qwen4-8G-Turbo context length configuration (tokens; edit and restart to apply)"
        "# Supported: 8192 ~ 1048576, 0 (= 1M), or shorthand like 128k / 256k / 1m"
        $InitCtx
    ) -join "`r`n"
    [System.IO.File]::WriteAllText($ContextFile, $CtxTemplate + "`r`n", $Utf8NoBom)
    Write-Host "  + Initialized $ContextFile with default context=$InitCtx"
} else {
    Write-Host "  + Preserved existing context configuration: $ContextFile"
}
if (-not (Test-Path $KeysFile)) {
    [System.IO.File]::WriteAllText($KeysFile, "# Qwen4 Production API Keys (one Bearer token per line)`r`n", $Utf8NoBom)
}

# Restrict NTFS permissions on api_keys.txt to SYSTEM, Administrators, and current user
icacls $KeysFile /inheritance:r /grant:r "SYSTEM:(F)" "Administrators:(F)" "$($env:USERNAME):(F)" | Out-Null

$ActiveKeys = @(Get-Content -Encoding UTF8 $KeysFile | ForEach-Object { $_.TrimStart([char]0xFEFF) } | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
if ($ActiveKeys.Count -eq 0) {
    throw "No active API key found in $KeysFile. Restore the existing production key file before installing."
}
Write-Host "  + Loaded $($ActiveKeys.Count) existing tenant API key(s) from $KeysFile"

Write-Host "=== [4/6] Verifying Model Weights & SM89 CUDA Engine Integrity ===" -ForegroundColor Cyan
$PythonExe = Join-Path $InstallDir "python\python.exe"
if (-not (Test-Path $PythonExe)) { $PythonExe = "python.exe" }
& $PythonExe -B -E -s -X utf8 (Join-Path $InstallDir "local.py") check

Write-Host "=== [5/6] Registering 24x7 Auto-Start Production Daemon (Qwen4ResponsesAPI) ===" -ForegroundColor Cyan
# Stop any existing manual instance cleanly
$RuntimeDir = Join-Path $InstallDir "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$StopFlag = Join-Path $RuntimeDir "watchdog.stop"
Set-Content -Path $StopFlag -Value "stop" -ErrorAction SilentlyContinue
if (Test-Path (Join-Path $RuntimeDir "watchdog.json")) {
    try {
        $OldState = Get-Content (Join-Path $RuntimeDir "watchdog.json") | ConvertFrom-Json
        if ($OldState.watchdog_pid) { Stop-Process -Id $OldState.watchdog_pid -Force -ErrorAction SilentlyContinue }
        if ($OldState.server_pid) { Stop-Process -Id $OldState.server_pid -Force -ErrorAction SilentlyContinue }
    } catch {}
}
Start-Sleep -Seconds 1
Remove-Item -Force $StopFlag -ErrorAction SilentlyContinue

$Nssm = Get-Command nssm.exe -ErrorAction SilentlyContinue
$ServiceName = "Qwen4ResponsesAPI"

if ($Nssm) {
    & $Nssm.Source stop $ServiceName 2>$null | Out-Null
    & $Nssm.Source remove $ServiceName confirm 2>$null | Out-Null
    $WatchdogScript = Join-Path $InstallDir "deploy\Watchdog-Server.ps1"
    $WatchdogArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$WatchdogScript`" -InstallDir `"$InstallDir`""
    if ($BindHost) { $WatchdogArgs += " -BindHost $BindHost" }
    if ($Port -ge 0) { $WatchdogArgs += " -Port $Port" }
    if ($Context -ge 0) { $WatchdogArgs += " -Context $Context" }
    if ($Parallel -ge 1) { $WatchdogArgs += " -Parallel $Parallel" }
    if ($MaxQueue -ge 0) { $WatchdogArgs += " -MaxQueue $MaxQueue" }
    if ($Threads -ge 0) { $WatchdogArgs += " -Threads $Threads" }
    & $Nssm.Source install $ServiceName "powershell.exe" $WatchdogArgs | Out-Null
    & $Nssm.Source set $ServiceName AppDirectory $InstallDir | Out-Null
    & $Nssm.Source set $ServiceName AppStdout (Join-Path $RuntimeDir "server.log") | Out-Null
    & $Nssm.Source set $ServiceName AppStderr (Join-Path $RuntimeDir "server.err.log") | Out-Null
    & $Nssm.Source set $ServiceName AppRotateFiles 1 | Out-Null
    & $Nssm.Source set $ServiceName AppRotateBytes 67108864 | Out-Null
    & $Nssm.Source set $ServiceName AppExit Default Restart | Out-Null
    & $Nssm.Source set $ServiceName AppRestartDelay 3000 | Out-Null
    & $Nssm.Source set $ServiceName Start SERVICE_AUTO_START | Out-Null
    Start-Service -Name $ServiceName
    Write-Host "  + Installed and started Windows Service '$ServiceName' via NSSM." -ForegroundColor Green
} else {
    Unregister-ScheduledTask -TaskName $ServiceName -Confirm:$false -ErrorAction SilentlyContinue
    $WatchdogScript = Join-Path $InstallDir "deploy\Watchdog-Server.ps1"
    $TaskArgs = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$WatchdogScript`" -InstallDir `"$InstallDir`""
    if ($BindHost) { $TaskArgs += " -BindHost $BindHost" }
    if ($Port -ge 0) { $TaskArgs += " -Port $Port" }
    if ($Context -ge 0) { $TaskArgs += " -Context $Context" }
    if ($Parallel -ge 1) { $TaskArgs += " -Parallel $Parallel" }
    if ($MaxQueue -ge 0) { $TaskArgs += " -MaxQueue $MaxQueue" }
    if ($Threads -ge 0) { $TaskArgs += " -Threads $Threads" }
    $Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $TaskArgs -WorkingDirectory $InstallDir
    $Trigger = New-ScheduledTaskTrigger -AtStartup
    $Principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
    $Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName $ServiceName -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings -Force | Out-Null
    Start-ScheduledTask -TaskName $ServiceName
    Write-Host "  + Registered and started 24x7 SYSTEM Boot Daemon '$ServiceName' with Watchdog auto-restart." -ForegroundColor Green
}

Write-Host "=== [6/6] Waiting for SM89 Engine Warmup & Running Production Readiness Check ===" -ForegroundColor Cyan
$ProbeHost = if ($BindHost -eq "0.0.0.0") { "127.0.0.1" } else { $BindHost }
$ReadyUrl = "http://" + $ProbeHost + ":" + $Port + "/v1/ready"
$Deadline = (Get-Date).AddMinutes(4)
$Ready = $false
while ((Get-Date) -lt $Deadline) {
    try {
        $Resp = Invoke-WebRequest -Uri $ReadyUrl -UseBasicParsing -TimeoutSec 5
        if ($Resp.StatusCode -eq 200) {
            $Ready = $true
            break
        }
    } catch {}
    Start-Sleep -Seconds 2
}

if (-not $Ready) {
    throw "Service did not become ready within 4 minutes. Inspect $RuntimeDir\server.log and $RuntimeDir\server.err.log"
}

$FirstKey = (Get-Content -Encoding UTF8 $KeysFile |
    ForEach-Object { $_.TrimStart([char]0xFEFF) } |
    Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") } |
    Select-Object -First 1).Split("#")[0].Trim()
$BaseEndpoint = "http://" + $ProbeHost + ":" + $Port
& $PythonExe -B (Join-Path $InstallDir "deploy\Verify-Production.py") --base-url $BaseEndpoint --api-key $FirstKey
Write-Host "`n[PRODUCTION READY] Qwen4-35B-A3B Responses API is live on $BaseEndpoint/v1/responses" -ForegroundColor Green
