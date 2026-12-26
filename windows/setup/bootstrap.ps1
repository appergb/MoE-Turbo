[CmdletBinding()]
param([ValidateSet('uv', 'git')][string] $Tool)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $root
$tools = Join-Path $root '.work\tools'
$cache = Join-Path $root '.work\cache\downloads'
$env:TEMP = Join-Path $root '.work\tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
foreach ($dir in @($tools, $cache, $env:TEMP)) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
}
$packages = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'tools.json') -Raw | ConvertFrom-Json
$pin = $packages.$Tool
$destination = Join-Path $tools $Tool
if (Test-Path -LiteralPath (Join-Path $destination $pin.executable) -PathType Leaf) { exit 0 }
if (Test-Path -LiteralPath $destination) { throw "Incomplete tool folder. Preserving $destination" }
$archive = Join-Path $cache ($pin.sha256 + '.zip')
$stage = Join-Path $env:TEMP ("prepare-" + [guid]::NewGuid().ToString('N'))
$partial = "$stage.zip"
try {
    if (!(Test-Path -LiteralPath $archive)) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $pin.url -OutFile $partial -UseBasicParsing -TimeoutSec 600
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $partial).Hash -ne $pin.sha256) {
            throw "Invalid $Tool release hash"
        }
        Move-Item -LiteralPath $partial -Destination $archive
    }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $pin.sha256) {
        throw "Invalid cached $Tool release"
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $stage
    if (!(Test-Path -LiteralPath (Join-Path $stage $pin.executable) -PathType Leaf)) {
        throw "Missing executable in $Tool release"
    }
    [IO.Directory]::Move($stage, $destination)
} finally {
    if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Force -Recurse }
}
