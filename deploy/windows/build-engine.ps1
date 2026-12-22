param(
    [Parameter(Mandatory = $true)]
    [string]$SourceDir,
    [string]$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path,
    [string]$CudaArch = "89",
    [string]$BuildDir = "",
    [int]$Jobs = 0
)

$ErrorActionPreference = "Stop"
$SourceDir = (Resolve-Path $SourceDir).Path
$RepoDir = (Resolve-Path $RepoDir).Path
$PrefillHeader = Join-Path $SourceDir "engine\src\poly\prefill_prof.hpp"
if (-not (Test-Path -LiteralPath $PrefillHeader)) {
    throw "Missing prefill_prof.hpp. Run deploy\windows\prepare-source.ps1 with a new directory first."
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "MSVC cl.exe was not found. Run this script from an x64 Native Tools / Developer PowerShell for VS 2022."
}
if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) { throw "cmake.exe was not found in PATH." }
if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue)) { throw "ninja.exe was not found in PATH." }

$RawArch = (($CudaArch.Trim().ToLowerInvariant() -replace '^sm', '') -replace '\.', '')
if ($RawArch -notmatch '^\d{2,3}$') {
    throw "Invalid CUDA architecture '$CudaArch'. Use a value such as 89 or sm_89."
}
if ($Jobs -le 0) { $Jobs = [Environment]::ProcessorCount }
if (-not $BuildDir) { $BuildDir = Join-Path $env:TEMP "qwen4-build-sm$RawArch" }
$VisionBuildDir = "$BuildDir-vision"

$EngineSource = Join-Path $SourceDir "engine"
$VisionSource = Join-Path $SourceDir "terminal\tools\vision"

function Find-BuiltBinary([string]$Root, [string]$FileName) {
    $Top = Join-Path $Root $FileName
    if (Test-Path -LiteralPath $Top -PathType Leaf) { return $Top }
    $Found = Get-ChildItem -LiteralPath $Root -Filter $FileName -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $Found) { throw "Built binary not found under ${Root}: $FileName" }
    return $Found.FullName
}

$ConfigureArgs = @(
    "-G", "Ninja",
    "-S", $EngineSource,
    "-B", $BuildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSTRATA_ENABLE_CUDA=ON",
    "-DSTRATA_BUILD_TESTS=OFF",
    "-DSTRATA_NATIVE_EXPERTS=ON",
    "-DSTRATA_PORTABLE=ON",
    "-DCMAKE_CUDA_ARCHITECTURES=${RawArch}-real"
)
& cmake @ConfigureArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed for the native engine" }
& cmake --build $BuildDir --target strata-poly --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "Build failed for strata-poly" }

$VisionArgs = @(
    "-G", "Ninja",
    "-S", $VisionSource,
    "-B", $VisionBuildDir,
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSTRATA_PORTABLE=ON"
)
& cmake @VisionArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed for strata-vision" }
& cmake --build $VisionBuildDir --target strata-vision --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "Build failed for strata-vision" }

$EngineName = "qwen4-sm$RawArch.exe"
$PolyDir = Join-Path $RepoDir "lowbit\poly"
$NativeDir = Join-Path $RepoDir "native"
New-Item -ItemType Directory -Force -Path $PolyDir, $NativeDir | Out-Null
$BuiltEngine = Find-BuiltBinary -Root $BuildDir -FileName "strata-poly.exe"
$BuiltVision = Find-BuiltBinary -Root $VisionBuildDir -FileName "strata-vision.exe"
Copy-Item -Force -LiteralPath $BuiltEngine -Destination (Join-Path $PolyDir $EngineName)
Copy-Item -Force -LiteralPath $BuiltVision -Destination (Join-Path $PolyDir "strata-vision.exe")

$EnginePath = Join-Path $PolyDir $EngineName
$VisionPath = Join-Path $PolyDir "strata-vision.exe"
$EngineSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $EnginePath).Hash.ToLowerInvariant()
$VisionSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $VisionPath).Hash.ToLowerInvariant()

$InfoPath = Join-Path $NativeDir "build-info.json"
$SourceInfo = Get-Content -Raw -Encoding UTF8 $InfoPath | ConvertFrom-Json

$CudaVersion = ""
$Nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if (-not $Nvcc -and $env:CUDA_PATH) {
    $Candidate = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
    if (Test-Path -LiteralPath $Candidate) { $Nvcc = Get-Item -LiteralPath $Candidate }
}
if ($Nvcc) {
    $NvccPath = if ($Nvcc.Source) { $Nvcc.Source } else { $Nvcc.FullName }
    $NvccText = ((& $NvccPath --version) | Out-String)
    if ($NvccText -match 'release ([0-9.]+)') { $CudaVersion = $Matches[1] }
}

$CompilerVersion = ""
$Cl = Get-Command cl.exe -ErrorAction SilentlyContinue
if ($Cl) {
    $ClText = ((& $Cl.Source 2>&1) | Out-String)
    if ($ClText -match 'Version ([0-9.]+)') { $CompilerVersion = $Matches[1] }
}

$Metadata = [ordered]@{
    upstream = [string]$SourceInfo.upstream
    upstream_repo = [string]$SourceInfo.upstream_repo
    platform = "windows-x64"
    target_arch = "sm_$RawArch"
    cuda_version = $CudaVersion
    host_compiler = "msvc"
    msvc_compiler_version = $CompilerVersion
    built_at = (Get-Date).ToString("o")
    installed_path = "lowbit/poly/$EngineName"
    installed_sha256 = $EngineSha
    vision_path = "lowbit/poly/strata-vision.exe"
    vision_sha256 = $VisionSha
    patch_path = [string]$SourceInfo.patch_path
    patch_sha256 = [string]$SourceInfo.patch_sha256
    patched_tree = [string]$SourceInfo.patched_tree
}
$Json = ($Metadata | ConvertTo-Json -Depth 4) + "`n"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$PrimaryInfo = Join-Path $NativeDir "build-info-windows.json"
$ArchInfo = Join-Path $NativeDir "build-info-windows-sm$RawArch.json"
[System.IO.File]::WriteAllText($PrimaryInfo, $Json, $Utf8NoBom)
[System.IO.File]::WriteAllText($ArchInfo, $Json, $Utf8NoBom)

Write-Host "engine: $EnginePath"
Write-Host "engine sha256: $EngineSha"
Write-Host "engine architecture: sm_$RawArch ($EngineName)"
Write-Host "build metadata: $PrimaryInfo"
