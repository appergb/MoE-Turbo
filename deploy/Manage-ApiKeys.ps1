param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("list", "add", "revoke")]
    [string]$Action,
    [string]$Tenant = "default",
    [string]$Match = "",
    [string]$KeysFile = (Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..")).Path "config\api_keys.txt"),
    [switch]$ReloadService
)

$ErrorActionPreference = "Stop"
$ConfigDir = Split-Path -Parent $KeysFile
New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
if (-not (Test-Path $KeysFile)) {
    Set-Content -Encoding UTF8 -Path $KeysFile -Value "# Qwen4 Production API Keys (one Bearer token per line)"
}

function New-ApiKey([string]$Label) {
    $Bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($Bytes)
    $Hex = -join ($Bytes | ForEach-Object { $_.ToString("x2") })
    $Clean = ($Label -replace "[^a-zA-Z0-9_-]", "")
    if (-not $Clean) { $Clean = "prod" }
    return "sk-qwen4-$Clean-$Hex"
}

$Lines = Get-Content -Encoding UTF8 $KeysFile

switch ($Action) {
    "list" {
        $Idx = 0
        foreach ($Ln in $Lines) {
            $Trimmed = $Ln.Trim()
            if (-not $Trimmed -or $Trimmed.StartsWith("#")) { continue }
            $Idx++
            $Parts = $Trimmed -split "\s*#\s*", 2
            $KeyPart = $Parts[0].Trim()
            $Note = if ($Parts.Count -gt 1) { $Parts[1] } else { "" }
            $Masked = if ($KeyPart.Length -gt 18) { $KeyPart.Substring(0, 14) + "..." + $KeyPart.Substring($KeyPart.Length - 6) } else { "***" }
            Write-Host ("[{0}] {1}   ({2})" -f $Idx, $Masked, $Note)
        }
        if ($Idx -eq 0) { Write-Host "No active API keys configured in $KeysFile" }
    }
    "add" {
        $Key = New-ApiKey -Label $Tenant
        $Stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        Add-Content -Encoding UTF8 -Path $KeysFile -Value "$Key  # tenant=$Tenant created=$Stamp"
        Write-Host "Issued new API key for tenant '$Tenant':" -ForegroundColor Green
        Write-Host $Key -ForegroundColor Cyan
    }
    "revoke" {
        if (-not $Match) { throw "Pass -Match <key_prefix_or_tenant> for revoke" }
        $Kept = @()
        $Removed = 0
        foreach ($Ln in $Lines) {
            if ($Ln.Trim().StartsWith("#") -or -not $Ln.Trim()) {
                $Kept += $Ln
            } elseif ($Ln -like "*$Match*") {
                $Removed++
            } else {
                $Kept += $Ln
            }
        }
        Set-Content -Encoding UTF8 -Path $KeysFile -Value $Kept
        Write-Host "Revoked $Removed matching key(s)." -ForegroundColor Yellow
    }
}

if ($ReloadService) {
    $Svc = Get-Service -Name "Qwen4ResponsesAPI" -ErrorAction SilentlyContinue
    if ($Svc) {
        Restart-Service -Name "Qwen4ResponsesAPI" -Force
        Write-Host "Restarted Windows Service Qwen4ResponsesAPI." -ForegroundColor Green
    } elseif (Get-ScheduledTask -TaskName "Qwen4ResponsesAPI" -ErrorAction SilentlyContinue) {
        $InstallDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
        $WatchdogJson = Join-Path $InstallDir "runtime\watchdog.json"
        if (Test-Path $WatchdogJson) {
            $State = Get-Content $WatchdogJson | ConvertFrom-Json
            if ($State.server_pid) { Stop-Process -Id $State.server_pid -Force -ErrorAction SilentlyContinue }
            Write-Host "Triggered watchdog zero-downtime reload of serve.py." -ForegroundColor Green
        }
    }
}
