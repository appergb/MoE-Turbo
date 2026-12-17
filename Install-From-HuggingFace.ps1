<#
.SYNOPSIS
    One-click installer and incremental updater for Qwen4-8G-Turbo (Windows x64) from Hugging Face Hub (with hf-mirror.com domestic acceleration).
.DESCRIPTION
    Zero prerequisites (uses Windows 10/11 built-in curl.exe and tar.exe).
    - Auto-selects domestic mirror (https://hf-mirror.com) with automatic fallback to https://huggingface.co
    - Resumable downloads (-C -) and SHA-256 skip for unchanged files (ideal for fast incremental updates)
    - Extracts bundled Python 3.12 runtime (python-runtime.zip)
    - Verifies full package integrity and checks 32 GB Windows pagefile headroom for 1M lossless Q8_0 context
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64"
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Install-From-HuggingFace.ps1 -Target "D:\Qwen4" -Endpoint "https://huggingface.co"
#>
param(
    [string]$Target = ".\Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64",
    [string]$RepoId = "TRIPqing/Qwen4-8G-Turbo-Win64",
    [string]$Revision = "main",
    [string]$Endpoint = "auto",
    [switch]$SkipVerify
)

$ErrorActionPreference = 'Stop'

$curl = "$env:SystemRoot\System32\curl.exe"
$tar  = "$env:SystemRoot\System32\tar.exe"
if (-not (Test-Path $curl)) { throw "Built-in curl.exe not found at $curl (Windows 10 1803+ / Windows 11 required)." }
if (-not (Test-Path $tar))  { throw "Built-in tar.exe not found at $tar." }

$targetDir = [System.IO.Path]::GetFullPath($Target)
New-Item -ItemType Directory -Path $targetDir -Force | Out-Null

# Build ordered list of endpoints (hf-mirror first in auto mode for fast domestic downloads, then huggingface.co)
$endpoints = @()
if ($Endpoint -eq "auto") {
    $endpoints = @("https://hf-mirror.com", "https://huggingface.co")
} else {
    $endpoints = @($Endpoint.TrimEnd('/'))
}

Write-Host "=== Qwen4-8G-Turbo Hugging Face Installer / Updater ===" -ForegroundColor Cyan
Write-Host "Repo   : https://huggingface.co/$RepoId"
Write-Host "Target : $targetDir"

# Stop running service cleanly if updating an existing installation
$localPy = Join-Path $targetDir "local.py"
$embPy   = Join-Path $targetDir "python\python.exe"
if ((Test-Path $localPy) -and (Test-Path $embPy)) {
    Write-Host "[1/5] Stopping any running Qwen4 service in target directory..." -ForegroundColor Yellow
    try { & $embPy $localPy stop 2>$null | Out-Null } catch {}
    Start-Sleep -Seconds 2
}

# Fetch SHA256SUMS.txt manifest and pick working primary endpoint
$manifestPath = Join-Path $targetDir "SHA256SUMS.txt"
$activeEndpoint = $null
Write-Host "[2/5] Downloading SHA256SUMS.txt manifest..." -ForegroundColor Cyan
foreach ($ep in $endpoints) {
    $manifestUrl = "$ep/$RepoId/resolve/$Revision/SHA256SUMS.txt"
    Write-Host "  Trying $ep ..." -ForegroundColor DarkGray
    & $curl -fSL --connect-timeout 15 --max-time 60 --retry 3 --retry-delay 2 "$manifestUrl" -o $manifestPath
    if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $manifestPath) -and (Get-Item -LiteralPath $manifestPath).Length -gt 200) {
        $firstLine = (Get-Content -LiteralPath $manifestPath -TotalCount 1 -Encoding UTF8)
        if ($firstLine -match 'SHA-256|^[0-9a-fA-F]{64}\s+') {
            $activeEndpoint = $ep
            break
        }
    }
}
if (-not $activeEndpoint) {
    throw "Failed to download valid SHA256SUMS.txt from: $($endpoints -join ', ')"
}
Write-Host "  Using endpoint: $activeEndpoint" -ForegroundColor Green

$fallbackEndpoints = @($activeEndpoint) + @($endpoints | Where-Object { $_ -ne $activeEndpoint })

$entries = @()
foreach ($rawLine in Get-Content -LiteralPath $manifestPath -Encoding UTF8) {
    $line = $rawLine.Trim()
    if (-not $line -or $line.StartsWith("#")) { continue }
    if ($line -match '^([0-9a-fA-F]{64})\s+(.+)$') {
        $entries += [pscustomobject]@{
            Sha256 = $matches[1].ToLowerInvariant()
            Rel    = $matches[2].Trim()
        }
    }
}
if ($entries.Count -eq 0) { throw "No file entries parsed from SHA256SUMS.txt" }

# Skip helper files not needed inside the runtime directory itself
$skipRel = @("Qwen4-Update-20261217-Win64.zip", "Apply-Update.ps1", "Install-From-HuggingFace.ps1", "Qwen4-LAN-client.zip")
$downloadList = $entries | Where-Object { $skipRel -notcontains $_.Rel }

Write-Host "[3/5] Syncing $($downloadList.Count) files (resumable + SHA-256 skip)..." -ForegroundColor Cyan
$pythonArchiveUpdated = $false
$idx = 0
foreach ($item in $downloadList) {
    $idx++
    $relWin = $item.Rel -replace '/', '\'
    $dst = Join-Path $targetDir $relWin
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }

    $needDownload = $true
    if (Test-Path -LiteralPath $dst) {
        $existingHash = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($existingHash -eq $item.Sha256) {
            Write-Host ("  [{0}/{1}] OK (cached) {2}" -f $idx, $downloadList.Count, $item.Rel) -ForegroundColor DarkGray
            $needDownload = $false
        }
    }

    if ($needDownload) {
        $encodedPath = ($item.Rel -split '/' | ForEach-Object { [System.Uri]::EscapeDataString($_) }) -join '/'
        $downloaded = $false
        foreach ($ep in $fallbackEndpoints) {
            $url = "$ep/$RepoId/resolve/$Revision/$encodedPath"
            Write-Host ("  [{0}/{1}] Downloading {2} ({3}) ..." -f $idx, $downloadList.Count, $item.Rel, $ep) -ForegroundColor Green
            & $curl -fL -C - --retry 8 --retry-delay 5 --progress-bar "$url" -o $dst
            if ($LASTEXITCODE -ne 0) {
                Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
                & $curl -fL --retry 5 --retry-delay 5 --progress-bar "$url" -o $dst
            }
            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $dst)) {
                $actualHash = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($actualHash -eq $item.Sha256) {
                    $downloaded = $true
                    break
                } else {
                    Write-Host "    SHA-256 mismatch from $ep (got $actualHash), retrying next endpoint..." -ForegroundColor Yellow
                    Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
                }
            }
        }
        if (-not $downloaded) {
            throw "Failed to download and verify $($item.Rel) (expected SHA-256 $($item.Sha256))"
        }
        if ($item.Rel -eq "python-runtime.zip") {
            $pythonArchiveUpdated = $true
        }
    }
}

# Extract bundled Python 3.12 runtime when needed
$pyZip = Join-Path $targetDir "python-runtime.zip"
$pyExe = Join-Path $targetDir "python\python.exe"
if ((Test-Path -LiteralPath $pyZip) -and ($pythonArchiveUpdated -or -not (Test-Path -LiteralPath $pyExe))) {
    Write-Host "[4/5] Extracting bundled Python 3.12 runtime (python-runtime.zip)..." -ForegroundColor Cyan
    $pyDir = Join-Path $targetDir "python"
    if (Test-Path -LiteralPath $pyDir) {
        Remove-Item -LiteralPath $pyDir -Recurse -Force
    }
    & $tar -xf $pyZip -C $targetDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract python-runtime.zip" }
} else {
    Write-Host "[4/5] Bundled Python 3.12 runtime already up to date." -ForegroundColor DarkGray
}

# Clean stale __pycache__ and verify full package
$pycache = Join-Path $targetDir "qwen_local\__pycache__"
if (Test-Path -LiteralPath $pycache) { Remove-Item -LiteralPath $pycache -Recurse -Force -ErrorAction SilentlyContinue }
$verifiedStamp = Join-Path $targetDir "runtime\verified.json"
if (Test-Path -LiteralPath $verifiedStamp) { Remove-Item -LiteralPath $verifiedStamp -Force -ErrorAction SilentlyContinue }

if (-not $SkipVerify) {
    Write-Host "[5/5] Verifying full package integrity..." -ForegroundColor Cyan
    Push-Location $targetDir
    try {
        & $pyExe -B -E -s -X utf8 -c "from qwen_local.lowbit_engine import verify_package; verify_package(full=True); print('PACKAGE_VERIFIED_OK')"
        if ($LASTEXITCODE -ne 0) { throw "Package verification failed!" }
    } finally {
        Pop-Location
    }
}

# Advisory check for 32 GB Windows Commit Limit (pagefile >= 32 GB recommended for >200K-1M context)
try {
    $os = Get-CimInstance Win32_OperatingSystem
    $ramGb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1)
    $commitGb = [math]::Round($os.TotalVirtualMemorySize / 1MB, 1)
    if ($ramGb -le 36 -and $commitGb -lt 56) {
        Write-Host ""
        Write-Host "[TIP] Detected $ramGb GiB RAM / $commitGb GiB Windows Commit Limit." -ForegroundColor Yellow
        Write-Host "      For >200K-1M lossless Q8_0 context without HTTP 503, ensure Windows pagefile >= 32 GB." -ForegroundColor Yellow
    }
} catch {}

Write-Host ""
Write-Host "Install / Update Complete! Launch service with:" -ForegroundColor Green
Write-Host "  cd `"$targetDir`""
Write-Host "  .\Qwen4.cmd start"
