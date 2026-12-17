"""User-local settings for one opt-in Windows LAN endpoint. No secrets in the distribution."""

import hashlib
import ipaddress
import json
import os
import secrets
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALL = hashlib.sha256(str(ROOT).casefold().encode()).hexdigest()[:12]
PRIVATE = Path(os.environ["LOCALAPPDATA"]) / "Qwen4Local" / INSTALL
CONFIG = PRIVATE / "network.json"
KEY = PRIVATE / "lan-key.txt"
CERT = PRIVATE / "lan-cert.pem"
TLS_KEY = PRIVATE / "lan-private.pem"
POWERSHELL = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
FIREWALL = ROOT / "setup_tools/lan_firewall.ps1"
RFC1918 = tuple(map(ipaddress.ip_network, ("192.168.0.0/16", "172.16.0.0/12", "10.0.0.0/8")))
DISCOVER = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$all = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object {
    $adapter = $_
    $profile = Get-NetConnectionProfile -InterfaceIndex $adapter.ifIndex -ErrorAction SilentlyContinue
    if ($profile) {
        Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $adapter.ifIndex |
        Where-Object { $_.AddressState -eq 'Preferred' -and -not $_.SkipAsSource } |
        ForEach-Object { [PSCustomObject]@{
            address=$_.IPAddress; prefix=[int]$_.PrefixLength; adapter=$adapter.InterfaceGuid
            index=[int]$adapter.ifIndex; name=$profile.Name
        }}
    }
})
ConvertTo-Json -InputObject $all -Compress
"""


def run_ps(*args, timeout=30):
    child = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", *args],
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=timeout,
    )
    if child.returncode:
        raise RuntimeError("Windows network command failed; check adapter and Administrator privileges.")
    return child.stdout.decode("utf-8-sig").strip()


def subnet(address, prefix):
    iface = ipaddress.IPv4Interface(f"{address}/{prefix}")
    network = iface.network
    if (
        network.prefixlen > 30
        or iface.ip in (network.network_address, network.broadcast_address)
        or not any(network.subnet_of(net) for net in RFC1918)
    ):
        raise ValueError("Select a private IPv4 address on a physical network adapter.")
    return network


def discover(*, address=None, pinned=None):
    matches = []
    for nic in json.loads(run_ps("-Command", DISCOVER)):
        if address and nic["address"] != address:
            continue
        try:
            network = str(subnet(nic["address"], nic["prefix"]))
        except ValueError:
            continue
        nic["profile"] = hashlib.sha256(nic.pop("name").encode()).hexdigest()
        nic["network"] = network
        if pinned and any(nic[k] != pinned[k] for k in ("adapter", "network", "profile")):
            continue
        matches.append(nic)
    if not matches:
        raise RuntimeError("Configured LAN subnet not found. Reconnect or re-run Enable-LAN.cmd.")
    if len(matches) != 1:
        raise RuntimeError("Multiple network adapters detected; pass --address <LAN-IPv4> to Qwen4.cmd lan on.")
    return matches[0]


def firewall(nic, action="Status"):
    return run_ps(
        "-File",
        FIREWALL,
        "-Action",
        action,
        "-Index",
        str(nic["index"]),
        "-Address",
        nic["address"],
        "-Prefix",
        str(nic["prefix"]),
        timeout=180,
    )


def write_private(path, value):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + secrets.token_hex(8) + ".tmp")
    try:
        tmp.write_text(value + "\n", encoding="utf8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_key():
    key = KEY.read_text(encoding="ascii").strip()
    if not key.startswith("sk-q4-") or len(key) < 45 or not key.isprintable():
        raise RuntimeError("Invalid LAN API key; run Qwen4.cmd lan rotate.")
    return key


def rotate_key():
    write_private(KEY, "sk-q4-" + secrets.token_urlsafe(32))


def read_config():
    if CONFIG.is_file():
        return json.loads(CONFIG.read_bytes())
    return None


def enable(address=None, transport=None):
    nic = discover(address=address)
    previous = read_config() or {}
    if transport is None and all(previous.get(k)==nic[k] for k in ("adapter","profile","network")):
        transport = previous.get("transport")
    nic["transport"] = transport or "http"
    if nic["transport"] not in ("http", "https"):
        raise ValueError("Invalid LAN transport")
    if not KEY.is_file():
        rotate_key()
    read_key()
    write_private(CONFIG, json.dumps(nic, indent=2))
    return nic


def settings():
    pinned = read_config()
    if not pinned or pinned.get("disabled"):
        return None
    nic = discover(pinned=pinned)
    nic["transport"] = pinned.get("transport", "https")
    return nic, read_key()


def tls_context(address):
    """A per-install server certificate pinned by LAN clients. Never change system trust."""
    import ssl
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    ip = ipaddress.IPv4Address(address)
    now = datetime.now(timezone.utc)
    current = None
    if CERT.is_file() and TLS_KEY.is_file():
        current = x509.load_pem_x509_certificate(CERT.read_bytes())
        san = current.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        if ip not in san.get_values_for_type(x509.IPAddress) or current.not_valid_after_utc <= now:
            current = None
    if current is None:
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, str(ip))])
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=10))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), critical=False)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256())
        )
        write_private(
            TLS_KEY,
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            ).decode(),
        )
        write_private(CERT, cert.public_bytes(serialization.Encoding.PEM).decode())
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(CERT, TLS_KEY)
    return ctx
