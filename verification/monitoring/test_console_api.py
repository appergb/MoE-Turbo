from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from monitoring.console.api import mount
from monitoring.health.meters import Meters
from monitoring.health.trace import trace_snapshot

CONSOLE = Path(__file__).resolve().parents[2] / "monitoring" / "console"


class Snapshot:
    def __init__(self, value):
        self.value = value

    def snapshot(self):
        return self.value


def build_app(tmp_path, networks=("127.0.0.1/32",)):
    chart = tmp_path / "chart.umd.min.js"
    chart.write_text("/* chart */", encoding="utf-8")
    traffic = Meters(wall=lambda: 1000.0).snapshot()
    traffic["engine"] = trace_snapshot(
        [{"gpu_experts": 2, "cpu_experts": 3, "req_id": "must-not-leak"}]
    )
    hardware = {
        "gpu": "RTX 4070",
        "cpu": "Test CPU",
        "samples": [{"at": 1000, "cpu_pct": 10.0, "disk_read": 1.5, "disk_write": 0.5}],
    }
    plan = {"draft": "mtp", "context": 32768, "concurrency": 1, "kv": "q8_0"}
    return mount(
        "test-model",
        plan,
        Snapshot(traffic),
        Snapshot(hardware),
        chart,
        networks=list(networks),
    )


def test_status_dashboard_alias_and_read_only_methods(tmp_path):
    app = build_app(tmp_path)
    client = TestClient(app, client=("127.0.0.1", 51234))
    status = client.get("/status")
    assert status.status_code == 200
    data = status.json()
    assert data["model"] == "test-model"
    assert data["plan"]["context"] == 32768
    assert "now" in data["traffic"] and "series" in data["traffic"]
    assert "samples" in data["hardware"]
    assert data["traffic"]["engine"] == {"gpu_experts": 2, "cpu_experts": 3}
    assert "must-not-leak" not in status.text
    assert status.headers["cache-control"] == "no-store"
    assert status.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in status.headers["content-security-policy"]

    index = (CONSOLE / "index.html").read_text(encoding="utf-8")
    root = client.get("/")
    dashboard = client.get("/dashboard")
    assert root.status_code == 200
    assert dashboard.status_code == 200
    assert dashboard.text == index
    assert root.text == index
    assert dashboard.headers["cache-control"] == "no-cache"
    assert dashboard.headers["x-frame-options"] == "DENY"
    assert client.get("/dashboard?item=screen.js").text == index
    assert client.get("/screen.js").status_code == 200
    assert client.get("/chart.js").text == "/* chart */"
    assert client.get("/not-a-file").status_code == 404

    for method in ("post", "put", "patch", "delete"):
        response = getattr(client, method)("/status")
        assert response.status_code == 405
        assert response.headers["allow"] == "GET, HEAD"
        assert getattr(client, method)("/dashboard").status_code == 405
    head = client.head("/dashboard")
    assert head.status_code == 200
    assert client.head("/status").status_code == 200


def test_private_network_allow_list_blocks_other_clients(tmp_path):
    app = build_app(tmp_path, networks=("10.0.0.0/8",))
    allowed = TestClient(app, client=("10.1.2.3", 3333))
    denied = TestClient(app, client=("192.168.1.50", 3333))
    assert allowed.get("/status").status_code == 200
    assert allowed.get("/dashboard").status_code == 200
    assert denied.get("/status").status_code == 403
    assert denied.get("/dashboard").status_code == 403
    assert denied.post("/status").status_code == 403
