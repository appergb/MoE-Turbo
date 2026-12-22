param(
    [Parameter(Mandatory = $true)]
    [string]$Destination,
    [string]$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$ErrorActionPreference = "Stop"
$RepoDir = (Resolve-Path $RepoDir).Path
$InfoPath = Join-Path $RepoDir "native\build-info.json"
if (-not (Test-Path -LiteralPath $InfoPath)) {
    throw "Missing source metadata: $InfoPath"
}
$Info = Get-Content -Raw -Encoding UTF8 $InfoPath | ConvertFrom-Json
$Patch = Join-Path $RepoDir ([string]$Info.patch_path)
if (-not (Test-Path -LiteralPath $Patch)) {
    throw "Missing patch: $Patch"
}

$ActualPatchSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $Patch).Hash.ToLowerInvariant()
if ($ActualPatchSha -ne ([string]$Info.patch_sha256).ToLowerInvariant()) {
    throw "Patch SHA-256 mismatch: expected $($Info.patch_sha256), got $ActualPatchSha"
}
if (Test-Path -LiteralPath $Destination) {
    throw "Destination already exists: $Destination. Choose a new directory for a clean tree."
}

New-Item -ItemType Directory -Path $Destination | Out-Null
$Destination = (Resolve-Path $Destination).Path
& git -C $Destination init -q
if ($LASTEXITCODE -ne 0) { throw "git init failed" }
& git -C $Destination config core.autocrlf false
& git -C $Destination fetch --depth=1 --no-tags ([string]$Info.upstream_repo) ([string]$Info.upstream)
if ($LASTEXITCODE -ne 0) { throw "git fetch failed" }
& git -C $Destination checkout --quiet --detach FETCH_HEAD
if ($LASTEXITCODE -ne 0) { throw "git checkout failed" }
& git -C $Destination apply --index --check $Patch
if ($LASTEXITCODE -ne 0) { throw "git apply --check failed" }
& git -C $Destination apply --index $Patch
if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
& git -C $Destination diff --cached --check
if ($LASTEXITCODE -ne 0) { throw "Patched diff failed whitespace check" }

$Tree = ((& git -C $Destination write-tree) | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw "git write-tree failed" }
if ($Tree -ne [string]$Info.patched_tree) {
    throw "Patched tree mismatch: expected $($Info.patched_tree), got $Tree"
}
Write-Host "Verified PolyStrata $($Info.upstream) + Qwen4 patch (tree $Tree)"
