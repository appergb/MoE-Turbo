#Requires -RunAsAdministrator
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("CloudflareTunnel", "Caddy")]
    [string]$Mode,
    [Parameter(Mandatory = $true)]
    [string]$Domain,
    [string]$TunnelToken = "",
    [int]$UpstreamPort = 8051
)

$ErrorActionPreference = "Stop"

if ($Mode -eq "CloudflareTunnel") {
    Write-Host "=== Installing Cloudflare Tunnel Public HTTPS Gateway ($Domain -> localhost:$UpstreamPort) ===" -ForegroundColor Cyan
    if (-not (Get-Command cloudflared.exe -ErrorAction SilentlyContinue)) {
        winget install --id Cloudflare.cloudflared --accept-package-agreements --accept-source-agreements -e
    }
    $CfExe = (Get-Command cloudflared.exe -ErrorAction SilentlyContinue).Source
    if (-not $CfExe) {
        $CfExe = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
    }
    if (-not (Test-Path $CfExe)) {
        throw "cloudflared.exe not found after installation."
    }
    if (-not $TunnelToken) {
        Write-Host "cloudflared installed at: $CfExe"
        Write-Host "To bind via Zero-Trust Dashboard Token, re-run with -TunnelToken <EYJ...>, or configure deploy\cloudflared-config.yml and run:"
        Write-Host "  cloudflared service install"
        exit 0
    }
    & $CfExe service uninstall 2>$null
    & $CfExe service install $TunnelToken
    Start-Service cloudflared
    Write-Host "[OK] Cloudflare Tunnel Windows service active for domain: $Domain" -ForegroundColor Green
}
elseif ($Mode -eq "Caddy") {
    Write-Host "=== Installing Caddy Automatic HTTPS Reverse Proxy ($Domain -> localhost:$UpstreamPort) ===" -ForegroundColor Cyan
    if (-not (Get-Command caddy.exe -ErrorAction SilentlyContinue)) {
        winget install --id CaddyServer.Caddy --accept-package-agreements --accept-source-agreements -e
    }
    $CaddyDir = "C:\ProgramData\Qwen4\caddy"
    New-Item -ItemType Directory -Force -Path $CaddyDir | Out-Null
    $Template = Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot "Caddyfile")
    $Rendered = $Template.Replace("<YOUR_API_DOMAIN>", $Domain).Replace(":8051", ":$UpstreamPort")
    $TargetCaddyfile = Join-Path $CaddyDir "Caddyfile"
    [System.IO.File]::WriteAllText($TargetCaddyfile, $Rendered, (New-Object System.Text.UTF8Encoding($false)))

    New-NetFirewallRule -Name "Qwen4-Caddy-HTTPS" -DisplayName "Qwen4 Caddy HTTPS (80/443)" `
        -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 80,443 -ErrorAction SilentlyContinue | Out-Null

    Write-Host "Rendered production Caddyfile to $TargetCaddyfile" -ForegroundColor Green
    Write-Host "Start Caddy service with: caddy run --config `"$TargetCaddyfile`"" -ForegroundColor Cyan
}
