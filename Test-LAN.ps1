# HTTP on the trusted LAN. Use -Certificate only for an HTTPS installation.
[CmdletBinding()]
param([string]$Address,[string]$Certificate,[switch]$UseServerKey)
$ErrorActionPreference = 'Stop'
if (-not $Address) { $Address = Read-Host 'Qwen4 LAN IPv4' }
$ip = [ipaddress]::Parse($Address.Trim())
$hostIP = $ip.IPAddressToString
if ($hostIP -notmatch '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)') {
    throw 'Expected a private IPv4 address.'
}
$scheme = if ($Certificate) { 'https' } else { 'http' }
$url = $scheme + "://$hostIP" + ':8051/v1/models'
if ($UseServerKey) {
    $root=$PSScriptRoot
    if (-not (Test-Path -LiteralPath (Join-Path $root 'python\python.exe'))) {
        $root=Join-Path $root 'release\Qwen4-35B-A3B-Q4_K_M-Win64'
    }
    $sha=[Security.Cryptography.SHA256]::Create()
    $id=([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant()))) -replace '-','').Substring(0,12).ToLowerInvariant()
    $privateRoot=Join-Path $env:LOCALAPPDATA "Qwen4Local\$id"
    $config=Get-Content -LiteralPath (Join-Path $privateRoot 'network.json') -Raw -Encoding utf8 | ConvertFrom-Json
    if ($config.address -ne $hostIP -or $config.disabled -or $config.transport -ne $scheme) { throw 'Address or transport does not match configured listener.' }
    $secret=ConvertTo-SecureString (Get-Content -LiteralPath (Join-Path $privateRoot 'lan-key.txt') -Raw).Trim() -AsPlainText -Force
} else {
    $secret = Read-Host 'Qwen4 API key' -AsSecureString
}
if ($Certificate -and -not ('Qwen4Pin' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Net.Security;
using System.Security.Cryptography.X509Certificates;
public static class Qwen4Pin {
    public static RemoteCertificateValidationCallback Pin(string pem) {
        var expected = new X509Certificate2(pem);
        return (sender, certificate, chain, errors) =>
            certificate != null && (errors & ~SslPolicyErrors.RemoteCertificateChainErrors) == 0
            && DateTime.Now >= expected.NotBefore && DateTime.Now <= expected.NotAfter
            && certificate.GetRawCertDataString() == expected.GetRawCertDataString();
    }
}
'@
}
$cred = [System.Management.Automation.PSCredential]::new('qwen', $secret)
$request = [System.Net.HttpWebRequest]::Create($url)
if ($Certificate) { $request.ServerCertificateValidationCallback=[Qwen4Pin]::Pin((Resolve-Path -LiteralPath $Certificate).Path) }
$request.Proxy = $null
$request.AllowAutoRedirect = $false
$request.Timeout = 10000
$request.Headers.Add('Authorization', 'Bearer ' + $cred.GetNetworkCredential().Password.Trim())
try {
    $response = $request.GetResponse()
    if ([int]$response.StatusCode -ne 200) { throw 'Unexpected response.' }
    $reader = [System.IO.StreamReader]::new($response.GetResponseStream())
    $list = $reader.ReadToEnd() | ConvertFrom-Json
    if ($list.data[0].id -ne 'Qwen4-35B-A3B') { throw 'Unexpected model.' }
    Write-Output ('OK  ' + $url + '  ' + $list.data[0].id + '  ' + $list.data[0].quantization)
} finally {
    if ($reader) { $reader.Dispose() }
    if ($response) { $response.Dispose() }
    $secret.Dispose()
}
