<#
.SYNOPSIS
    Apply the lightweight (~29 MB) 2026-12-17 performance update in-place to an
    existing Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64 portable installation.
.DESCRIPTION
    - Designed for users who ALREADY extracted the previous 33.6 GiB portable
      package so they do NOT need to re-download the full 9 split chunks.
    - Verifies Qwen4-Update-20261217-Win64.zip against SHA256SUMS.txt (if present)
      and verifies every extracted file against update-manifest.json.
    - Gracefully stops a running Qwen4 service before replacing files, backs up
      all overwritten files under backup-pre-20261217-<timestamp>\, clears stale
      caches, runs `.\Qwen4.cmd check --full`, and restarts the service if it was
      previously running.
    - Preserves all existing weights, LAN keys (%LOCALAPPDATA%\Qwen4Local\),
      desktop shortcuts, and conversation caches.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Apply-Update.ps1 -Target D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64
.EXAMPLE
    # Or copy Apply-Update.ps1 + Qwen4-Update-20261217-Win64.zip into the portable folder and run:
    powershell -ExecutionPolicy Bypass -File .\Apply-Update.ps1
#>
[CmdletBinding()]
param(
    [string]$Target = "",
    [switch]$SkipVerify,
    [switch]$NoRestart
)

$ErrorActionPreference = 'Stop'
$UpdateZipName = 'Qwen4-Update-20261217-Win64.zip'
$BundleName    = 'Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64'
$SrcDir        = $PSScriptRoot
$UpdateZip     = Join-Path $SrcDir $UpdateZipName

Write-Host "=== Qwen4-35B-A3B In-Place Updater (2026-12-17) ===" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $UpdateZip)) {
    throw "Missing $UpdateZipName in $SrcDir. Please place both Apply-Update.ps1 and $UpdateZipName in the same folder."
}

# 1. Locate existing portable installation
if (-not $Target) {
    $candidates = @(
        $SrcDir,
        (Join-Path $SrcDir $BundleName),
        (Join-Path $SrcDir 'Qwen4-35B-A3B-Q4_K_M-Win64'),
        (Split-Path -Parent $SrcDir)
    )
    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path -LiteralPath (Join-Path $cand 'Qwen4.cmd')) -and
            (Test-Path -LiteralPath (Join-Path $cand 'lowbit\poly\qwen4-sm89.exe'))) {
            $Target = $cand
            break
        }
    }
}
if (-not $Target) {
    throw "Could not auto-detect your existing Qwen4 portable folder. Re-run with: .\Apply-Update.ps1 -Target `"D:\path\to\$BundleName`""
}
$Target = [System.IO.Path]::GetFullPath($Target)
if (-not (Test-Path -LiteralPath (Join-Path $Target 'Qwen4.cmd')) -or
    -not (Test-Path -LiteralPath (Join-Path $Target 'lowbit\poly\qwen4-sm89.exe'))) {
    throw "Target directory does not look like a Qwen4 portable installation: $Target"
}

Write-Host "Update package : $UpdateZip"
Write-Host "Target folder  : $Target"

# 2. Optional SHA-256 verification against SHA256SUMS.txt
$SumsFile = Join-Path $SrcDir 'SHA256SUMS.txt'
if (-not $SkipVerify -and (Test-Path -LiteralPath $SumsFile)) {
    $expected = $null
    foreach ($line in (Get-Content -LiteralPath $SumsFile -Encoding UTF8)) {
        if ($line.Trim() -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            if ($matches[2].Trim() -eq $UpdateZipName) {
                $expected = $matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if ($expected) {
        Write-Host "[1/6] Verifying $UpdateZipName SHA-256..." -NoNewline -ForegroundColor Yellow
        $actual = (Get-FileHash -LiteralPath $UpdateZip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            Write-Host " MISMATCH!" -ForegroundColor Red
            throw "SHA-256 mismatch for $UpdateZipName! Expected $expected, got $actual."
        }
        Write-Host " OK" -ForegroundColor Green
    }
} else {
    Write-Host "[1/6] Skipping outer SHA256SUMS.txt check; will verify every file via update-manifest.json." -ForegroundColor DarkYellow
}

# 3. Extract update zip to temp staging directory and verify manifest
Add-Type -AssemblyName System.IO.Compression.FileSystem
$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("qwen4-update-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

try {
    Write-Host "[2/6] Staging and verifying update payload..." -ForegroundColor Yellow
    [System.IO.Compression.ZipFile]::ExtractToDirectory($UpdateZip, $StageDir)
    $ManifestPath = Join-Path $StageDir 'update-manifest.json'
    if (-not (Test-Path -LiteralPath $ManifestPath)) {
        throw "Update archive is missing update-manifest.json."
    }
    $Manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $RelFiles = @($Manifest.files.PSObject.Properties | ForEach-Object { $_.Name })
    foreach ($rel in $RelFiles) {
        $staged = Join-Path $StageDir ($rel -replace '/', '\')
        if (-not (Test-Path -LiteralPath $staged)) {
            throw "Missing staged file: $rel"
        }
        $got = (Get-FileHash -LiteralPath $staged -Algorithm SHA256).Hash.ToLowerInvariant()
        $want = $Manifest.files.PSObject.Properties[$rel].Value.sha256.ToLowerInvariant()
        if ($got -ne $want) {
            throw "Corrupted staged file ${rel}: expected $want, got $got"
        }
    }
    Write-Host ("      Verified {0} update files (engine SHA-256: {1}...)" -f $RelFiles.Count, $Manifest.engine_sha256.Substring(0, 16)) -ForegroundColor Green

    # 4. Stop running service cleanly ONLY if it is running from this target folder
    $WasRunning = $false
    try {
        $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8051/health' -TimeoutSec 2 -ErrorAction Stop
        if ($h -and $h.version -eq 'qwen4-local/1' -and $h.pid) {
            $procPath = ""
            try { $procPath = (Get-Process -Id ([int]$h.pid) -ErrorAction Stop).Path } catch {}
            $sameInstall = (-not $procPath) -or ($procPath.StartsWith($Target, [System.StringComparison]::OrdinalIgnoreCase))
            if ($sameInstall) {
                $WasRunning = $true
                if ($h.state -eq 'generating' -or ($h.inference -and $h.inference.in_use -gt 0)) {
                    throw "A request is currently generating on http://127.0.0.1:8051. Wait for it to finish and re-run Apply-Update.ps1."
                }
                Write-Host "[3/6] Stopping running Qwen4 service cleanly..." -ForegroundColor Yellow
                Push-Location $Target
                try {
                    & (Join-Path $Target 'Qwen4.cmd') stop
                    if ($LASTEXITCODE -ne 0) { throw "Qwen4.cmd stop exited with code $LASTEXITCODE." }
                } finally {
                    Pop-Location
                }
                Start-Sleep -Seconds 2
            } else {
                Write-Host "[3/6] Port 8051 is served by another directory ($procPath); patching $Target without touching it." -ForegroundColor DarkYellow
            }
        }
    } catch [System.Net.WebException] {
        Write-Host "[3/6] Service is not running (good to patch)." -ForegroundColor Green
    } catch {
        if ($_.Exception.Message -like '*generating*' -or $_.Exception.Message -like '*Qwen4.cmd stop*') {
            throw
        }
        Write-Host "[3/6] Service is not running (good to patch)." -ForegroundColor Green
    }

    # 5. Backup existing files and overlay updated files
    $BackupDir = Join-Path $Target ("backup-pre-20261217-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Write-Host "[4/6] Backing up previous files to $BackupDir and applying update..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null

    foreach ($rel in $RelFiles) {
        $winRel = $rel -replace '/', '\'
        $dst = Join-Path $Target $winRel
        if (Test-Path -LiteralPath $dst) {
            $bak = Join-Path $BackupDir $winRel
            $bakParent = Split-Path -Parent $bak
            if (-not (Test-Path -LiteralPath $bakParent)) {
                New-Item -ItemType Directory -Path $bakParent -Force | Out-Null
            }
            Copy-Item -LiteralPath $dst -Destination $bak -Force
        }
        $dstParent = Split-Path -Parent $dst
        if (-not (Test-Path -LiteralPath $dstParent)) {
            New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
        }
        $staged = Join-Path $StageDir $winRel
        $tmp = "$dst.incoming"
        Copy-Item -LiteralPath $staged -Destination $tmp -Force
        Move-Item -LiteralPath $tmp -Destination $dst -Force
    }

    # Clear stale pycache and verified.json stamp
    $pycache = Join-Path $Target 'qwen_local\__pycache__'
    if (Test-Path -LiteralPath $pycache) {
        Remove-Item -LiteralPath $pycache -Recurse -Force -ErrorAction SilentlyContinue
    }
    $stamp = Join-Path $Target 'runtime\verified.json'
    if (Test-Path -LiteralPath $stamp) {
        Remove-Item -LiteralPath $stamp -Force -ErrorAction SilentlyContinue
    }
    Write-Host "      Applied all $($RelFiles.Count) updated files cleanly." -ForegroundColor Green

    # 6. Full package SHA-256 verification
    Write-Host "[5/6] Running .\Qwen4.cmd check --full (verifying all weights & new engine SHA-256)..." -ForegroundColor Yellow
    Push-Location $Target
    try {
        & (Join-Path $Target 'Qwen4.cmd') check --full
        if ($LASTEXITCODE -ne 0) {
            throw "Qwen4.cmd check --full failed (exit code $LASTEXITCODE)! Your previous files are preserved in $BackupDir."
        }
    } finally {
        Pop-Location
    }

    if ($WasRunning -and -not $NoRestart) {
        Write-Host "[6/6] Restarting Qwen4 service..." -ForegroundColor Yellow
        Push-Location $Target
        try {
            & (Join-Path $Target 'Qwen4.cmd') start
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "[6/6] Update complete! Run .\Qwen4.cmd start to launch the upgraded service." -ForegroundColor Green
    }

    Write-Host "`n=== Upgrade to 2026-12-17 Complete! ===" -ForegroundColor Green
    Write-Host "Rollback backup saved at: $BackupDir"
} finally {
    if (Test-Path -LiteralPath $StageDir) {
        Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
