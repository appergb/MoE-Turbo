#Requires -RunAsAdministrator
param(
    [string]$InstallDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8051,
    [int]$Context = 262144,
    [int]$Parallel = 1,
    [int]$MaxQueue = 64,
    [int]$Threads = 24,
    [string]$InitialTenant = "primary",
    [switch]$EnableOpenSSH = $true,
    [switch]$OpenLanPort = $true
)

$ErrorActionPreference = "Stop"
Set-Location $InstallDir

Write-Host "=== [1/6] Hardening Windows Power & Memory Settings for 24x7 Production ===" -ForegroundColor Cyan

# Disable AC sleep/hibernate so the server never drops offline during idle hours
powercfg /change standby-timeout-ac 0 | Out-Null
powercfg /change hibernate-timeout-ac 0 | Out-Null
powercfg /change disk-timeout-ac 0 | Out-Null
powercfg /change monitor-timeout-ac 15 | Out-Null
# Prevent Wi-Fi / Ethernet adapter power-saving sleep on AC power
powercfg -setacvalueindex SCHEME_CURRENT 19cbb8fa-5279-450e-9fac-8a3d5fedd0c1 12bbebe6-58d6-4636-95bb-3217ef867c1a 0 2>$null
powercfg /setactive SCHEME_CURRENT 2>$null
Write-Host "  + AC Standby & Hibernate disabled; network adapter power-saving set to Maximum Performance."

# Check pagefile capacity for 1M q8_0 KV cache (Windows WDDM pinned host pool)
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
        if (Get-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -ErrorAction SilentlyContinue) {
            Set-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -Enabled True -Direction Inbound -Action Allow
        } else {
            New-NetFirewallRule -Name "Qwen4-OpenSSH-LAN" -DisplayName "Qwen4 OpenSSH Management (LAN)" `
                -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 `
                -Profile Private,Domain | Out-Null
        }
        Write-Host "  + OpenSSH Server (TCP 22) enabled and allowed on Private LAN."
    } else {
        Write-Warning "OpenSSH Server (sshd) service not installed. Run: Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0"
    }
}

if ($OpenLanPort -and $BindHost -eq "0.0.0.0") {
    if (Get-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -ErrorAction SilentlyContinue) {
        Set-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -Enabled True -Direction Inbound -Action Allow
    } else {
        New-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -DisplayName "Qwen4 Responses API (TCP $Port)" `
            -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort $Port `
            -Profile Private,Domain | Out-Null
    }
    Write-Host "  + Opened TCP $Port on Private/Domain firewall profile."
} else {
    Remove-NetFirewallRule -Name "Qwen4-ResponsesAPI-Port" -ErrorAction SilentlyContinue
    Write-Host "  + Inference engine locked to $BindHost`:$Port (expose externally via HTTPS reverse proxy or Cloudflare Tunnel)."
}

Write-Host "=== [3/6] Initializing API Key Vault & NTFS Permissions ===" -ForegroundColor Cyan
$ConfigDir = Join-Path $InstallDir "config"
New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
$KeysFile = Join-Path $ConfigDir "api_keys.txt"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if (-not (Test-Path $KeysFile)) {
    [System.IO.File]::WriteAllText($KeysFile, "# Qwen4 Production API Keys (one Bearer token per line)`r`n", $Utf8NoBom)
}

# Restrict NTFS permissions on api_keys.txt to SYSTEM, Administrators, and current user
icacls $KeysFile /inheritance:r /grant:r "SYSTEM:(F)" "Administrators:(F)" "$($env:USERNAME):(F)" | Out-Null

$ActiveKeys = @(Get-Content -Encoding UTF8 $KeysFile |
    ForEach-Object { $_.TrimStart([char]0xFEFF) } |
    Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
if ($ActiveKeys.Count -eq 0) {
    throw "No active API key found in $KeysFile. Add one with .\\deploy\\Manage-ApiKeys.ps1 -Action add -Tenant $InitialTenant before installing."
}
Write-Host "  + Loaded $($ActiveKeys.Count) existing API key(s) from $KeysFile"

Write-Host "=== [4/6] Verifying Model Weights & SM89 CUDA Engine Integrity ===" -ForegroundColor Cyan
$PythonExe = Join-Path $InstallDir "python\python.exe"
if (-not (Test-Path $PythonExe)) { $PythonExe = "python.exe" }
& $PythonExe -B -E -s -X utf8 (Join-Path $InstallDir "local.py") check --full

Write-Host "=== [5/6] Registering 24x7 Auto-Start Production Daemon (Qwen4ResponsesAPI) ===" -ForegroundColor Cyan
# Stop any existing manual instance cleanly
$RuntimeDir = Join-Path $InstallDir "runtime"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$StopFlag = Join-Path $RuntimeDir "watchdog.stop"
Set-Content -Path $StopFlag -Value "stop" -ErrorAction SilentlyContinue
if (Test-Path (Join-Path $RuntimeDir "watchdog.json")) {
    try {
        $OldState = Get-Content (Join-Path $RuntimeDir "watchdog.json") | ConvertFrom-Json
        if ($OldState.server_pid) { Stop-Process -Id $OldState.server_pid -Force -ErrorAction SilentlyContinue }
        if ($OldState.watchdog_pid) { Stop-Process -Id $OldState.watchdog_pid -Force -ErrorAction SilentlyContinue }
    } catch {}
}
Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine -like "*$InstallDir*" -and
    $_.Name -in @("qwen4-sm89.exe", "python.exe", "powershell.exe")
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
Remove-Item -Force $StopFlag -ErrorAction SilentlyContinue

$Nssm = Get-Command nssm.exe -ErrorAction SilentlyContinue
$ServiceName = "Qwen4ResponsesAPI"

if ($Nssm) {
    & $Nssm.Source stop $ServiceName 2>$null | Out-Null
    & $Nssm.Source remove $ServiceName confirm 2>$null | Out-Null
    $WatchdogScript = Join-Path $InstallDir "deploy\Watchdog-Server.ps1"
    $WatchdogArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$WatchdogScript`" -InstallDir `"$InstallDir`""
    $WatchdogArgs += " -BindHost $BindHost -Port $Port -Context $Context -Parallel $Parallel -MaxQueue $MaxQueue -Threads $Threads -KeysFile `"$KeysFile`""
    & $Nssm.Source install $ServiceName "powershell.exe" $WatchdogArgs | Out-Null
    & $Nssm.Source set $ServiceName AppDirectory $InstallDir | Out-Null
    & $Nssm.Source set $ServiceName AppStdout (Join-Path $RuntimeDir "watchdog.log") | Out-Null
    & $Nssm.Source set $ServiceName AppStderr (Join-Path $RuntimeDir "watchdog.err.log") | Out-Null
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
    $TaskArgs += " -BindHost $BindHost -Port $Port -Context $Context -Parallel $Parallel -MaxQueue $MaxQueue -Threads $Threads -KeysFile `"$KeysFile`""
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
Write-Host "`n[PRODUCTION READY] Qwen4 Responses API is live on $BaseEndpoint/v1/responses" -ForegroundColor Green
