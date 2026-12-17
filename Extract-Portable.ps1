<#
.SYNOPSIS
    Verify SHA-256 checksums, assemble (if needed), and extract the
    Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64 portable package.
.DESCRIPTION
    - Verifies every split chunk (*.zip.001 .. *.zip.00N) against SHA256SUMS.txt.
    - If 7-Zip is installed, extracts directly from *.zip.001 (zero extra temp disk space).
    - Otherwise reassembles the ZIP64 archive via streaming I/O, verifies the full archive
      SHA-256, extracts via Windows built-in tar.exe (ZIP64-safe), and cleans up the
      temporary joined ZIP unless -KeepJoinedZip is specified.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Extract-Portable.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\Extract-Portable.ps1 -Destination D:\Qwen4
#>
[CmdletBinding()]
param(
    [string]$Destination = "",
    [switch]$SkipVerify,
    [switch]$KeepJoinedZip
)

$ErrorActionPreference = 'Stop'
$BaseName = 'Qwen4-35B-A3B-Heretic-v3-Q4_K_Pure-Win64'
$ZipName  = "$BaseName.zip"
$SrcDir   = $PSScriptRoot
if (-not $Destination) { $Destination = $SrcDir }
$Destination = [System.IO.Path]::GetFullPath($Destination)

Write-Host "=== Qwen4-35B-A3B Portable Extractor ===" -ForegroundColor Cyan
Write-Host "Source directory : $SrcDir"
Write-Host "Target directory : $Destination"

# 1. Parse SHA256SUMS.txt if present
$ExpectedHashes = @{}
$SumsFile = Join-Path $SrcDir 'SHA256SUMS.txt'
if (Test-Path -LiteralPath $SumsFile) {
    foreach ($line in (Get-Content -LiteralPath $SumsFile -Encoding UTF8)) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith('#')) { continue }
        if ($trimmed -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            $ExpectedHashes[$matches[2].Trim()] = $matches[1].ToLowerInvariant()
        }
    }
}

# 2. Discover chunks
$Parts = @(Get-ChildItem -LiteralPath $SrcDir -File -Filter "$ZipName.*" |
    Where-Object { $_.Name -match '\.zip\.\d{3}$' } |
    Sort-Object Name)

$ExpectedPartNames = @($ExpectedHashes.Keys | Where-Object { $_ -match '\.zip\.\d{3}$' } | Sort-Object)
if ($ExpectedPartNames.Count -gt 0) {
    $Missing = @($ExpectedPartNames | Where-Object { -not (Test-Path -LiteralPath (Join-Path $SrcDir $_)) })
    if ($Missing.Count -gt 0) {
        throw ("Missing split chunk(s): " + ($Missing -join ', ') + ". Please download all chunks into $SrcDir first.")
    }
    $Parts = @($ExpectedPartNames | ForEach-Object { Get-Item -LiteralPath (Join-Path $SrcDir $_) })
}

if ($Parts.Count -eq 0) {
    $SingleZip = Join-Path $SrcDir $ZipName
    if (-not (Test-Path -LiteralPath $SingleZip)) {
        throw "No $ZipName.001..N chunks or $ZipName found in $SrcDir."
    }
}

# 3. Verify SHA-256 of every chunk
if (-not $SkipVerify -and $ExpectedHashes.Count -gt 0) {
    Write-Host "`n[1/3] Verifying chunk SHA-256 checksums..." -ForegroundColor Yellow
    $idx = 0
    foreach ($part in $Parts) {
        $idx++
        $expected = $ExpectedHashes[$part.Name]
        if (-not $expected) { continue }
        Write-Host ("  ({0}/{1}) Hashing {2} ({3:N2} GiB)..." -f $idx, $Parts.Count, $part.Name, ($part.Length / 1GB)) -NoNewline
        $actual = (Get-FileHash -LiteralPath $part.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            Write-Host " MISMATCH!" -ForegroundColor Red
            throw "SHA-256 mismatch for $($part.Name)! Expected $expected, got $actual. Please re-download this single chunk."
        }
        Write-Host " OK" -ForegroundColor Green
    }
} elseif ($SkipVerify) {
    Write-Host "`n[1/3] Skipping SHA-256 verification (-SkipVerify)." -ForegroundColor DarkYellow
} else {
    Write-Host "`n[1/3] SHA256SUMS.txt not found; skipping checksum verification." -ForegroundColor DarkYellow
}

if (-not (Test-Path -LiteralPath $Destination)) {
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
}

# 4. Find 7-Zip if installed (zero extra temp space!)
$SevenZip = $null
foreach ($cand in @(
    (Get-Command '7z' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    'C:\Program Files\7-Zip\7z.exe',
    'C:\Program Files (x86)\7-Zip\7z.exe'
)) {
    if ($cand -and (Test-Path -LiteralPath $cand)) {
        $SevenZip = $cand
        break
    }
}

if ($Parts.Count -gt 0 -and $SevenZip -and -not $KeepJoinedZip) {
    Write-Host "`n[2/3] Detected 7-Zip ($SevenZip); extracting split archive directly (no extra temp copy)..." -ForegroundColor Yellow
    & $SevenZip x $Parts[0].FullName "-o$Destination" -y
    if ($LASTEXITCODE -ne 0) { throw "7-Zip extraction failed with exit code $LASTEXITCODE." }
} else {
    $JoinedZip = Join-Path $Destination $ZipName
    $CreatedTempZip = $false
    if ($Parts.Count -gt 0) {
        Write-Host "`n[2/3] Reassembling $($Parts.Count) chunks into $JoinedZip ..." -ForegroundColor Yellow
        $TotalBytes = ($Parts | Measure-Object -Property Length -Sum).Sum
        $DriveRoot = [System.IO.Path]::GetPathRoot($Destination)
        $DriveInfo = [System.IO.DriveInfo]::new($DriveRoot)
        $NeededBytes = [int64]($TotalBytes * 2.08)
        if ($DriveInfo.AvailableFreeSpace -lt $NeededBytes) {
            Write-Warning ("Drive $DriveRoot has {0:N1} GiB free; reassemble + extract needs ~{1:N1} GiB. Install 7-Zip to extract with half the space." -f ($DriveInfo.AvailableFreeSpace / 1GB), ($NeededBytes / 1GB))
        }
        $buf = New-Object byte[] (8 * 1024 * 1024)
        $outStream = [System.IO.File]::Open($JoinedZip, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $idx = 0
            foreach ($part in $Parts) {
                $idx++
                Write-Host ("  Appending ({0}/{1}) {2}..." -f $idx, $Parts.Count, $part.Name)
                $inStream = [System.IO.File]::OpenRead($part.FullName)
                try {
                    while (($read = $inStream.Read($buf, 0, $buf.Length)) -gt 0) {
                        $outStream.Write($buf, 0, $read)
                    }
                } finally {
                    $inStream.Dispose()
                }
            }
        } finally {
            $outStream.Dispose()
        }
        $CreatedTempZip = $true

        if (-not $SkipVerify -and $ExpectedHashes.ContainsKey($ZipName)) {
            Write-Host "  Verifying reassembled $ZipName SHA-256..." -NoNewline
            $fullHash = (Get-FileHash -LiteralPath $JoinedZip -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($fullHash -ne $ExpectedHashes[$ZipName]) {
                Write-Host " MISMATCH!" -ForegroundColor Red
                throw "Reassembled ZIP SHA-256 mismatch! Expected $($ExpectedHashes[$ZipName]), got $fullHash."
            }
            Write-Host " OK" -ForegroundColor Green
        }
    } else {
        $JoinedZip = Join-Path $SrcDir $ZipName
    }

    Write-Host "`n[3/3] Extracting ZIP64 archive with built-in tar.exe (this takes ~1-3 minutes on NVMe)..." -ForegroundColor Yellow
    & "$env:SystemRoot\System32\tar.exe" -xf $JoinedZip -C $Destination
    if ($LASTEXITCODE -ne 0) { throw "tar.exe extraction failed with exit code $LASTEXITCODE." }

    if ($CreatedTempZip -and -not $KeepJoinedZip) {
        Write-Host "  Cleaning up temporary joined archive $JoinedZip ..."
        Remove-Item -LiteralPath $JoinedZip -Force
    }
}

$ExtractedRoot = Join-Path $Destination $BaseName
if (-not (Test-Path -LiteralPath (Join-Path $ExtractedRoot 'Qwen4.cmd'))) {
    throw "Extraction finished but Qwen4.cmd was not found under $ExtractedRoot."
}

Write-Host "`n=== Extraction Complete! ===" -ForegroundColor Green
Write-Host "Portable folder: $ExtractedRoot"
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  cd `"$ExtractedRoot`""
Write-Host "  .\Qwen4.cmd check --full"
Write-Host "  .\Qwen4.cmd start"
Write-Host "  powershell -ExecutionPolicy Bypass -File .\Install-Shortcuts.ps1"
