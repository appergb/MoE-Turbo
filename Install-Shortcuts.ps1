# Only writes the two desktop shortcuts. No logon task or startup entry.
$ErrorActionPreference='Stop'
$base=$PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $base 'python\pythonw.exe'))) {
    $base=Join-Path $base 'release\Qwen4-35B-A3B-Q4_K_M-Win64'
}
$exe=(Resolve-Path -LiteralPath (Join-Path $base 'python\pythonw.exe')).Path
$scriptFile=(Resolve-Path -LiteralPath (Join-Path $base 'desktop.py')).Path
$desktop=[Environment]::GetFolderPath('DesktopDirectory')
$shell=New-Object -ComObject WScript.Shell
foreach ($item in @(
    @{Name='Start Qwen4 Inference Service';Command='start';Icon=137;Help='Load Qwen4 and start localhost and configured LAN endpoints'},
    @{Name='Stop Qwen4 Inference Service';Command='stop';Icon=27;Help='Drain active requests, stop service, and release VRAM'}
)) {
    $path=Join-Path $desktop ($item.Name+'.lnk')
    $lnk=$shell.CreateShortcut($path)
    if ((Test-Path -LiteralPath $path) -and ($lnk.TargetPath -ne $exe -or $lnk.Arguments -notlike '*desktop.py*')) {
        throw 'Unrelated shortcut already exists.'
    }
    $lnk.TargetPath=$exe
    $lnk.Arguments='-B -E -s -X utf8 "' + $scriptFile + '" ' + $item.Command
    $lnk.WorkingDirectory=$base
    $lnk.Description=$item.Help
    $lnk.IconLocation=$env:SystemRoot+'\System32\shell32.dll,'+$item.Icon
    $lnk.Save()
    Write-Output $path
}
