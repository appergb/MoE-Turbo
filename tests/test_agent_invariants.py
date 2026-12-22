"""Executable production invariants (replaces prose previously kept in AGENTS.md).

Every assertion here encodes a claim that used to live in agent instructions or
docs. If a change intentionally alters one of these invariants, update this test
with explicit user approval rather than editing prose.
"""

import hashlib
import inspect
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from qwen_local import lowbit_engine as engine
from qwen_local.api_protocol import ALLOWED_INCLUDE, Responses, validate_include
from qwen_local.config import ConfigError, load_config, validate_config
from qwen_local.inputs import CAPABILITIES
from qwen_local.session import DEFAULT_EFFORT, resolve_effort
import serve

ROOT = Path(__file__).resolve().parents[1]


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


class ConfigInvariants(unittest.TestCase):
    def test_versioned_config_pins_production_baseline(self):
        cfg = load_config()
        self.assertEqual(cfg["model"]["backend"], "q4")
        self.assertEqual(cfg["model"]["ple"], "q8_0")
        self.assertEqual(cfg["model"]["context_default"], 262144)
        self.assertEqual(cfg["model"]["max_context"], 1048576)
        self.assertEqual(cfg["model"]["default_max_output_tokens"], 131072)
        self.assertIsNone(cfg["model"]["default_reasoning_effort"])
        self.assertIs(cfg["server"]["warm"], True)
        native = cfg["native"]
        self.assertEqual(native["dense_requant"], "q6_k")
        self.assertEqual(native["snap_dtype"], "f32")
        self.assertEqual(native["kv_format"], "q8_0")
        self.assertEqual(native["checkpoint_dtype"], "q8_0")
        self.assertEqual(native["kv_block_cache_threshold"], 65536)
        self.assertEqual(native["kv_block_cache_size"], 4096)
        self.assertEqual(native["kv_block_stage_above"], 0)
        self.assertEqual(
            native["vram_reserve_mib"],
            {"linux": 192, "windows_single_short": 448, "windows_multi_short": 384, "windows_long": 512},
        )
        env = native["environment_defaults"]
        self.assertEqual(env["STRATA_POLY_HC_NATIVE"], "1")
        self.assertEqual(env["QWEN_KV_INDEX_BF16"], "1")
        self.assertEqual(env["STRATA_POLY_DF2_SCREEN_VOCAB"], "0")
        self.assertEqual(env["STRATA_POLY_DF2_TIER_EN"], "65536")
        self.assertEqual(env["STRATA_POLY_OMNI_TREE"], "1")
        self.assertEqual(env["STRATA_POLY_HYBRID_MEGA"], "1")
        self.assertEqual(env["STRATA_POLY_CPU_SPIN_US"], "500")

    def test_config_rejects_unknown_fields_and_bad_types(self):
        cfg = load_config()
        bad = json.loads(json.dumps(cfg))
        bad["native"]["mystery_flag"] = 1
        with self.assertRaises(ConfigError):
            validate_config(bad)
        bad = json.loads(json.dumps(cfg))
        bad["server"]["port"] = True
        with self.assertRaises(ConfigError):
            validate_config(bad)

    def test_context_file_default(self):
        self.assertEqual(engine.load_context_config(), 262144)
        self.assertEqual(engine.resolve_context(), (262144, str(engine.CONTEXT_CONFIG_FILE)))

    def test_engine_package_identity(self):
        self.assertEqual(engine.SERVING_PLE, "q8_0")
        self.assertEqual(engine.PACKAGE_PLE, "iq4_nl")
        self.assertEqual(engine.PLE_CACHE[engine.SERVING_PLE].name, "ple-cache-q8.bin")
        self.assertEqual(engine.PLE_CACHE[engine.PACKAGE_PLE].name, "ple-cache-q4k.bin")
        self.assertEqual(engine.EDITION, "heretic-v3")
        self.assertEqual(engine.QUANTIZATION, "Q4_K_Pure")
        self.assertEqual(engine.model_path("ple").name, "Qwen4-35B-A3B-ngram-Q8_0.gguf")

    def test_build_info_pins_native_engine_and_patch(self):
        info = json.loads((ROOT / "native" / "build-info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["target_arch"], "sm_89")
        self.assertEqual(info["upstream"], "5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30")
        self.assertEqual(info["installed_sha256"], "55833aa8bdc42d6473508236f861690632274864a46e17d73ca21474e79f7278")
        self.assertEqual(info["installed_path"], "lowbit/poly/qwen4-sm89.exe")
        patch_file = ROOT / info["patch_path"]
        self.assertTrue(patch_file.is_file())
        self.assertEqual(hashlib.sha256(patch_file.read_bytes()).hexdigest(), info["patch_sha256"])


    def test_patch_ships_prefill_profiler_as_a_new_file(self):
        patch = (ROOT / "native" / "qwen4-sm89.patch").read_text(encoding="utf-8")
        path = "engine/src/poly/prefill_prof.hpp"
        header = f"diff --git a/{path} b/{path}\n"
        self.assertEqual(patch.count(header), 1)
        entry = patch.split(header)[1].split("\ndiff --git ", 1)[0]
        self.assertIn(f"--- /dev/null\n+++ b/{path}\n", entry)
        for name in ("prefill_prof_record", "prefill_prof_flush"):
            self.assertIn(f"+inline void {name}(", entry)
        self.assertIn("STRATA_POLY_PREFILL_PROFILE", entry)


class PlatformInvariants(unittest.TestCase):
    """Regression lock for headless Linux support (paths, VRAM reserve, systemd assets)."""

    def test_engine_paths_match_host_platform(self):
        if engine.IS_WINDOWS:
            self.assertEqual(engine.EXE, ".exe")
            self.assertEqual(engine.LOCAL_ENGINE.name, "qwen4-sm89.exe")
            self.assertEqual(engine.VISION_ENGINE.name, "strata-vision.exe")
        else:
            self.assertFalse(engine.IS_WINDOWS)
            self.assertEqual(engine.EXE, "")
            self.assertEqual(engine.LOCAL_ENGINE.name, "qwen4-sm89")
            self.assertEqual(engine.VISION_ENGINE.name, "strata-vision")
            names = [Path(path).name for path, _ in engine.production_files()]
            self.assertEqual([n for n in names if n.endswith((".exe", ".dll"))], [])
            vision_src = (ROOT / "qwen_local" / "vision.py").read_text(encoding="utf-8")
            self.assertNotIn("strata-vision.exe", vision_src)

    def test_vram_reserve_linux_matrix_override_and_windows(self):
        def val(context, multi):
            return str(engine.vram_reserve_mib(context, multi)).strip()

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(val(262144, False), "192")
            self.assertEqual(val(1048576, False), "192")
        with patch.dict(os.environ, {"QWEN_VRAM_RESERVE_MIB": "256"}, clear=True):
            self.assertEqual(val(262144, False), "256")
        with patch.dict(os.environ, {"QWEN_VRAM_RESERVE_MIB": "10"}, clear=True):
            self.assertEqual(val(262144, False), "192")
        with patch.object(engine, "IS_WINDOWS", True), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(val(262144, False), "448")
            self.assertEqual(val(262144, True), "384")
            self.assertEqual(val(1048576, False), "512")

    def test_linux_deploy_assets_and_script_syntax(self):
        linux = ROOT / "deploy" / "linux"
        for name in ("prepare-source.sh", "build-engine.sh", "install-service.sh", "qwen4-responses.service", "qwen4-tune.service", "tune-host.sh"):
            self.assertTrue((linux / name).is_file(), name)
        service = (linux / "qwen4-responses.service").read_text(encoding="utf-8")
        for token in ("[Unit]", "ExecStart=", "Restart=always", "WantedBy=multi-user.target"):
            self.assertIn(token, service)
        install = (linux / "install-service.sh").read_text(encoding="utf-8")
        for token in ("systemctl daemon-reload", "systemctl enable"):
            self.assertIn(token, install)
        build = (linux / "build-engine.sh").read_text(encoding="utf-8")
        self.assertIn("qwen4-sm", build)
        self.assertIn("CMAKE_CUDA_ARCHITECTURES", build)
        self.assertIn("strata-vision", build)
        if os.name != "nt":
            import subprocess
            for script in linux.glob("*.sh"):
                res = subprocess.run(["bash", "-n", str(script)], capture_output=True)
                self.assertEqual(res.returncode, 0, f"bash -n failed: {script.name}")


class EngineCommandInvariants(unittest.TestCase):
    def _command(self, *, context=262144, slots=0, windows=True, draft="df2", key="q4", env=None):
        tmp = tempfile.mkdtemp()
        patches = [
            patch.object(engine, "second_shard", lambda model: None),
            patch.object(engine, "executable", lambda: Path("/bin/true")),
            patch.object(engine, "repo_path", lambda rel: Path(tmp) / rel),
            patch.object(engine, "IS_WINDOWS", windows),
            patch.dict(os.environ, env or {}, clear=True),
        ]
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            return engine.poly_command(key, draft, context, 24, Path("/profiles/prod.prof"), False, slots=slots)

    def test_256k_single_slot_command_matches_production_baseline(self):
        cmd = self._command()
        self.assertEqual(_flag(cmd, "--max-context"), "262144")
        self.assertEqual(_flag(cmd, "--kv"), "q8_0")
        self.assertEqual(_flag(cmd, "--dense-requant"), "q6_k")
        self.assertEqual(_flag(cmd, "--snap-dtype"), "f32")
        self.assertEqual(_flag(cmd, "--pin-workers"), "auto")
        self.assertEqual(_flag(cmd, "--checkpoint-dtype"), "q8_0")
        self.assertEqual(_flag(cmd, "--vram-reserve-mib"), "448")
        self.assertEqual(_flag(cmd, "--expert-swaps"), "0")
        self.assertEqual(_flag(cmd, "--kv-block-cache"), "4096")
        self.assertEqual(_flag(cmd, "--kv-block-stage-above"), "0")
        self.assertTrue(_flag(cmd, "--ple-gguf").endswith("Qwen4-35B-A3B-ngram-Q8_0.gguf"))
        for forbidden in ("--vram-physical", "--hc-fp8", "--basinkv-qsa"):
            self.assertNotIn(forbidden, cmd)
        linux_cmd = self._command(windows=False)
        self.assertNotIn("--pin-workers", linux_cmd)
        linux_pinned = self._command(windows=False, env={"QWEN_PIN_WORKERS": "0-23"})
        self.assertEqual(_flag(linux_pinned, "--pin-workers"), "0-23")
        win_unpinned = self._command(windows=True, env={"QWEN_PIN_WORKERS": "off"})
        self.assertNotIn("--pin-workers", win_unpinned)

    def test_kv_block_cache_only_for_single_slot_at_least_64k(self):
        below = self._command(context=65535)
        self.assertNotIn("--kv-block-cache", below)
        at = self._command(context=65536)
        self.assertIn("--kv-block-cache", at)
        multi = self._command(context=262144, slots=2)
        self.assertNotIn("--kv-block-cache", multi)
        self.assertEqual(_flag(multi, "--batch"), "2")
        self.assertEqual(_flag(multi, "--kv"), "q8_0")

    def test_windows_1m_uses_lazy_vmm_kv_to_preserve_cold_mirror(self):
        windows = self._command(context=1048576, windows=True)
        self.assertNotIn("--kv-block-cache", windows)
        linux = self._command(context=1048576, windows=False)
        self.assertIn("--kv-block-cache", linux)

    def test_vram_reserve_matrix_and_override(self):
        cases = [
            (True, 131072, 0, "448"),
            (True, 262144, 0, "448"),
            (True, 262144, 2, "384"),
            (True, 524288, 0, "512"),
            (False, 262144, 0, "192"),
        ]
        for windows, context, slots, expected in cases:
            with self.subTest(windows=windows, context=context, slots=slots):
                cmd = self._command(context=context, slots=slots, windows=windows)
                self.assertEqual(_flag(cmd, "--vram-reserve-mib"), expected)
        with patch.object(engine, "IS_WINDOWS", True), patch.dict(os.environ, {"QWEN_VRAM_RESERVE_MIB": "600"}):
            self.assertEqual(engine.vram_reserve_mib(262144, False), "600")
        with patch.object(engine, "IS_WINDOWS", True), patch.dict(os.environ, {"QWEN_VRAM_RESERVE_MIB": "10"}):
            self.assertEqual(engine.vram_reserve_mib(262144, False), "448")

    def test_env_defaults_and_secret_stripping(self):
        fake_psutil = types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(total=32 * 1024**3, available=20 * 1024**3)
        )
        with patch.dict(sys.modules, {"psutil": fake_psutil}), patch.object(engine, "IS_WINDOWS", False):
            with patch.dict(os.environ, {"QWEN_API_KEY": "secret", "QWEN_LOCAL_KEY": "secret"}, clear=True):
                env = engine.env(262144, 1)
        self.assertNotIn("QWEN_API_KEY", env)
        self.assertNotIn("QWEN_LOCAL_KEY", env)
        self.assertEqual(env["STRATA_POLY_HC_NATIVE"], "1")
        self.assertEqual(env["QWEN_KV_INDEX_BF16"], "1")
        self.assertEqual(env["STRATA_POLY_DF2_SCREEN_VOCAB"], "0")
        self.assertEqual(env["STRATA_PLE_CACHE_FILE"], str(engine.DEFAULT_PLE_CACHE))

    def test_windows_32gib_keeps_full_mirror_after_1m_host_kv(self):
        fake_psutil = types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(total=32 * 1024**3, available=20 * 1024**3)
        )
        with patch.dict(sys.modules, {"psutil": fake_psutil}), patch.object(engine, "IS_WINDOWS", True):
            with patch.dict(os.environ, {}, clear=True):
                env = engine.env(1048576, 1)
        self.assertEqual(env["STRATA_POLY_MIRROR_MAX_GIB"], "16.0")
        self.assertEqual(env["STRATA_POLY_MIRROR_LENT"], "0")
        self.assertEqual(env["STRATA_POLY_READ_MIB"], "128")

    def test_dynamic_cold_expert_mirror_pin_scales_with_context(self):
        def pin_for(context, slots=1):
            fake_psutil = types.SimpleNamespace(
                virtual_memory=lambda: types.SimpleNamespace(total=32 * 1024**3, available=20 * 1024**3)
            )
            with patch.dict(sys.modules, {"psutil": fake_psutil}), patch.object(engine, "IS_WINDOWS", True):
                with patch.dict(os.environ, {}, clear=True):
                    return engine.env(context, slots)["STRATA_POLY_MIRROR_PIN_GIB"]

        self.assertEqual(pin_for(262144), "8.0")
        self.assertEqual(pin_for(1048576), "2.1")
        self.assertNotEqual(pin_for(262144), "3.0")


class ProtocolInvariants(unittest.TestCase):
    def test_default_effort_is_passthrough_with_native_high_fallback(self):
        self.assertIsNone(DEFAULT_EFFORT)
        self.assertEqual(resolve_effort({}, None), "high")
        self.assertEqual(resolve_effort({"reasoning": {"effort": "xhigh"}}, None), "xhigh")
        self.assertEqual(resolve_effort({"reasoning": {"effort": "medium"}}, None), "high")
        self.assertEqual(resolve_effort({"reasoning_effort": "none"}, None), "off")
        response = Responses({"input": "hi"}, lambda *a, **k: None)
        self.assertEqual(response.base["reasoning"]["effort"], "high")

    def test_encrypted_reasoning_include_is_tolerated_but_not_emitted(self):
        self.assertIn("reasoning.encrypted_content", ALLOWED_INCLUDE)
        self.assertEqual(validate_include(["reasoning.encrypted_content"]), {"reasoning.encrypted_content"})
        response = Responses({"input": "hi", "include": ["reasoning.encrypted_content"]}, lambda *a, **k: None)
        self.assertEqual(response.include, {"reasoning.encrypted_content"})
        source = (ROOT / "qwen_local" / "api_protocol.py").read_text(encoding="utf-8")
        self.assertEqual(source.count('"reasoning.encrypted_content"'), 1)

    def test_removed_encrypted_reasoning_module_and_secrets(self):
        self.assertFalse((ROOT / "qwen_local" / "reasoning_crypto.py").exists())
        self.assertFalse((ROOT / "config" / "state_secret.txt").exists())
        for path in [*(ROOT / "qwen_local").glob("*.py"), ROOT / "serve.py", ROOT / "local.py", ROOT / "config.md"]:
            text = path.read_text(encoding="utf-8")
            for token in ("QWEN_STATE_SECRET", "reasoning_crypto", "state_secret.txt"):
                self.assertNotIn(token, text, f"{token} found in {path}")

    def test_capabilities_contract(self):
        self.assertIs(CAPABILITIES["background"], True)
        self.assertEqual(CAPABILITIES["include"], [])
        self.assertEqual(CAPABILITIES["stateful_modes"], ["previous_response_id", "conversation"])
        self.assertIn("response.reasoning_text.delta", CAPABILITIES["reasoning_stream"])


class AuthInvariants(unittest.TestCase):
    def test_api_key_file_handles_utf8_bom_and_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            keys = Path(tmp) / "api_keys.txt"
            key = "test-fixture-key-1"
            keys.write_bytes(("\ufeff# header comment\n" + key + "  # tenant=x\n").encode("utf-8"))
            digests = serve.load_api_key_digests(keys_file=keys)
        self.assertEqual(digests, [hashlib.sha256(key.encode("utf-8")).digest()])

    def test_authenticate_is_constant_time_and_tenant_is_digest_prefix(self):
        key = "test-fixture-key-2"
        fake = types.SimpleNamespace(key_digests=[hashlib.sha256(key.encode("utf-8")).digest()])
        self.assertEqual(serve.Service.authenticate(fake, [f"Bearer {key}"]), hashlib.sha256(key.encode()).hexdigest()[:24])
        self.assertIsNone(serve.Service.authenticate(fake, ["Bearer wrong"]))
        source = inspect.getsource(serve.Service.authenticate)
        self.assertIn("hmac.compare_digest", source)
        self.assertIn('hexdigest()[:24]', source)
        self.assertIn("utf-8-sig", inspect.getsource(serve.load_api_key_digests))


class HttpSurfaceInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_auth_and_tenants import ProductionFixture

        cls.KEY = "test-fixture-key-3"
        digests = serve.load_api_key_digests(keys_env=cls.KEY)
        cls.srv = serve.Service("127.0.0.1", 0, ProductionFixture(), api_key_digests=digests, max_queue=1, admin="local-admin")
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.srv.request_shutdown()
        cls.thread.join(timeout=5)
        cls.srv.server_close()

    def request(self, method, path, payload=None, *, key=None):
        headers = {}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())

    def test_public_probes_and_capabilities(self):
        for path in ("/health", "/v1/ready"):
            code, _ = self.request("GET", path)
            self.assertEqual(code, 200)
        code, _ = self.request("GET", "/v1/models")
        self.assertEqual(code, 401)
        code, caps = self.request("GET", "/v1/capabilities", key=self.KEY)
        self.assertEqual(code, 200)
        self.assertIs(caps["encrypted_reasoning"], False)
        self.assertIs(caps["background"], True)
        self.assertEqual(caps["include"], [])
        self.assertIsNone(caps["default_reasoning_effort"])
        self.assertEqual(caps["stateful_modes"], ["previous_response_id", "conversation"])

    def test_dashboard_page_and_data_are_available(self):
        req = urllib.request.Request(self.base + "/dashboard")
        with self.opener.open(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("Qwen4 monitor", resp.read().decode())
        code, data = self.request("GET", "/dashboard/data")
        self.assertEqual(code, 200)
        for section in ("availability", "performance", "experts", "hardware"):
            self.assertIsInstance(data[section], dict)

    def test_chat_completions_authenticated(self):
        code, body = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, key=self.KEY)
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")


class DeployInvariants(unittest.TestCase):
    def _read(self, rel):
        return (ROOT / rel).read_text(encoding="utf-8-sig")

    def test_powershell_scripts_write_config_without_bom(self):
        for name in (
            "deploy/Install-WindowsProduction.ps1",
            "deploy/Manage-ApiKeys.ps1",
            "deploy/windows/prepare-source.ps1",
            "deploy/windows/build-engine.ps1",
        ):
            text = self._read(name)
            self.assertNotIn("Set-Content -Encoding UTF8", text, name)
            self.assertNotIn("Add-Content -Encoding UTF8", text, name)
        self.assertIn("UTF8Encoding($false)", self._read("deploy/Install-WindowsProduction.ps1"))
        self.assertIn("UTF8Encoding($false)", self._read("deploy/Manage-ApiKeys.ps1"))
        self.assertIn("UTF8Encoding($false)", self._read("deploy/windows/build-engine.ps1"))

    def test_windows_source_build_scripts_are_present_and_versioned(self):
        prepare = self._read("deploy/windows/prepare-source.ps1")
        build = self._read("deploy/windows/build-engine.ps1")
        for token in ("build-info.json", "patch_sha256", "patched_tree", "git apply"):
            self.assertIn(token, prepare)
        for token in (
            "strata-poly",
            "strata-vision",
            "CMAKE_CUDA_ARCHITECTURES",
            "qwen4-sm",
            "build-info-windows.json",
            "installed_sha256",
        ):
            self.assertIn(token, build)

    def test_windows_service_and_watchdog_contract(self):
        install = self._read("deploy/Install-WindowsProduction.ps1")
        watchdog = self._read("deploy/Watchdog-Server.ps1")
        self.assertIn('$ServiceName = "Qwen4ResponsesAPI"', install)
        self.assertIn("powercfg /change standby-timeout-ac 0", install)
        self.assertIn("powercfg /change hibernate-timeout-ac 0", install)
        self.assertIn("watchdog.stop", watchdog)
        self.assertIn("runtime", watchdog)

    def test_linux_service_assets_exist(self):
        for rel in (
            "deploy/linux/build-engine.sh",
            "deploy/linux/install-service.sh",
            "deploy/linux/qwen4-responses.service",
            "deploy/linux/qwen4-tune.service",
            "deploy/linux/tune-host.sh",
        ):
            self.assertTrue((ROOT / rel).is_file(), rel)
        service = self._read("deploy/linux/qwen4-responses.service")
        self.assertIn("Restart=always", service)
        self.assertIn("ExecStart=__PYTHON__ -B serve.py", service)

    def test_removed_portable_distribution_entries_are_gone(self):
        for rel in ("UPDATE_AGENT.md", "Qwen4.cmd", "deploy/push_to_windows.sh", "setup_tools/deploy.py"):
            self.assertFalse((ROOT / rel).exists(), rel)

    def test_tests_are_self_contained(self):
        for path in (ROOT / "tests").glob("test_*.py"):
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?m)^\s*(?:from|import)\s+evals\b", path.name)


if __name__ == "__main__":
    unittest.main()
