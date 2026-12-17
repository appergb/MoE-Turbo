# This helper only manages the Qwen4 listener on the selected physical LAN.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][ValidateSet('Allow','Remove','Status')][string]$Action,
    [Parameter(Mandatory=$true)][int]$Index,
    [Parameter(Mandatory=$true)][ipaddress]$Address,
    [Parameter(Mandatory=$true)][ValidateRange(8,30)][int]$Prefix
)
$ErrorActionPreference = 'Stop'
$ruleName = 'Qwen4Local-LAN-TCP-8051'
$displayName = 'Qwen4 Local LAN API (TCP 8051)'
$base = Split-Path -Parent $PSScriptRoot
$program = Join-Path $base 'python\python.exe'
if (-not (Test-Path -LiteralPath $program -PathType Leaf)) {
    $program = Join-Path $base '.venv\Scripts\python.exe'
}
$program = (Resolve-Path -LiteralPath $program).Path
$ip = $Address.IPAddressToString
if ($ip -notmatch '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)') { throw 'An RFC1918 IPv4 address is required.' }
if (($ip.StartsWith('192.') -and $Prefix -lt 16) -or ($ip.StartsWith('172.') -and $Prefix -lt 12)) { throw 'Invalid private subnet.' }
$octets = $Address.GetAddressBytes()
$mask = [byte[]](0,0,0,0)
for ($i = 0; $i -lt 4; $i++) {
    $bits = [Math]::Max(0, [Math]::Min(8, $Prefix - 8 * $i))
    $mask[$i] = (255 -shl (8 - $bits)) -band 255
    $octets[$i] = $octets[$i] -band $mask[$i]
}
$network = ($octets -join '.') + '/' + $Prefix
$maskForm = ($octets -join '.') + '/' + ($mask -join '.')
function Get-Qwen4FirewallState {
    $policy = New-Object -ComObject HNetCfg.FwPolicy2
    $items = @($policy.Rules | Where-Object { $_.Name -eq $displayName -and $_.ApplicationName -eq $program })
    if ($items.Count -eq 0) { return 'missing' }
    if ($items.Count -ne 1) { return 'mismatch' }
    $r = $items[0]
    $nic = [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() | Where-Object {
        $_.Supports([System.Net.NetworkInformation.NetworkInterfaceComponent]::IPv4) -and
        $_.GetIPProperties().GetIPv4Properties().Index -eq $Index
    }
    if ($null -eq $nic) { return 'mismatch' }
    $bound = @($r.Interfaces)
    $names = @($nic.Name, $nic.Id)
    if ($r.Enabled -and $r.Direction -eq 1 -and $r.Action -eq 1 -and $r.Protocol -eq 6 -and
        $r.LocalPorts -eq '8051' -and $r.RemoteAddresses -in @($network,$maskForm) -and
        $r.LocalAddresses -in @($network,$maskForm) -and -not $r.EdgeTraversal -and
        $bound.Count -eq 1 -and $bound[0] -in $names) { return 'allowed' }
    return 'mismatch'
}
$state = Get-Qwen4FirewallState
if ($Action -eq 'Status') { Write-Output $state; exit 0 }
if (($Action -eq 'Allow' -and $state -eq 'allowed') -or ($Action -eq 'Remove' -and $state -eq 'missing')) {
    Write-Output $state
    exit 0
}
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $cmdArgs = @('-NoProfile','-NonInteractive','-File',('"' + $PSCommandPath + '"'),'-Action',$Action,
        '-Index',$Index,'-Address',$ip,'-Prefix',$Prefix)
    $systemPS = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $child = Start-Process -FilePath $systemPS -ArgumentList $cmdArgs -Verb RunAs -WindowStyle Hidden -PassThru -Wait
    if ($child.ExitCode -ne 0) { throw "Windows firewall setup failed (exit $($child.ExitCode))." }
    $state = Get-Qwen4FirewallState
    Write-Output $state
    if ($Action -eq 'Allow' -and $state -ne 'allowed') { exit 2 }
    if ($Action -eq 'Remove' -and $state -ne 'missing') { exit 3 }
    exit 0
}
if ($Action -eq 'Allow') {
    $nic = Get-NetAdapter -Physical | Where-Object { $_.ifIndex -eq $Index -and $_.Status -eq 'Up' }
    if (-not $nic -or $nic.Name -match '[*?\[\]]') { throw 'Physical adapter unavailable.' }
    $addressInfo = Get-NetIPAddress -InterfaceIndex $Index -IPAddress $ip -AddressFamily IPv4
    if ($addressInfo.PrefixLength -ne $Prefix -or $addressInfo.AddressState -ne 'Preferred') {
        throw 'Network changed. Run LAN setup again.'
    }
}
$existing = Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.DisplayName -ne $displayName) { throw 'Rule name conflict.' }
    Remove-NetFirewallRule -Name $ruleName
}
if ($Action -eq 'Allow') {
    New-NetFirewallRule -Name $ruleName -DisplayName $displayName -Direction Inbound -Action Allow -Enabled True -Profile Any -Protocol TCP -LocalPort 8051 -Program $program -InterfaceAlias $nic.Name -LocalAddress $network -RemoteAddress $network -EdgeTraversalPolicy Block | Out-Null
}
exit 0
