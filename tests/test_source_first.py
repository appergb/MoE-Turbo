"""Source-first delivery invariants: downloads, local builds and community manifests."""

import contextlib
import io
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import local
from qwen_local import lowbit_engine as engine
from setup_tools import fetch_lowbit
from tools import lint_repo

ROOT = Path(__file__).resolve().parents[1]


class SourceDownloadInvariants(unittest.TestCase):
    def test_default_key_set_and_destinations_match_reference_layout(self):
        expected_keys = (
            "heretic",
            "heretic-ple",
            "ple",
            "vision",
            "df2",
            "df2-cfg",
            "profile",
            "draft-vocab",
        )
        self.assertEqual(fetch_lowbit.DEFAULT_KEYS, expected_keys)
        relative = {
            key: fetch_lowbit.destination(key).relative_to(fetch_lowbit.BASE.parent).as_posix()
            for key in expected_keys
        }
        self.assertEqual(
            relative,
            {
                "heretic": "lowbit/Heretic-v3-Q4_K_Pure/Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf",
                "heretic-ple": "lowbit/Heretic-v3-Q4_K_Pure/Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00002-of-00002.gguf",
                "ple": "lowbit/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                "vision": "lowbit/mmproj-BF16.gguf",
                "df2": "lowbit/df2/model.safetensors",
                "df2-cfg": "lowbit/df2/config.json",
                "profile": "lowbit/poly/profiles/heretic-v3-q4k-pure.prof",
                "draft-vocab": "lowbit/poly/draft_vocab.bin",
            },
        )
        profile_url = fetch_lowbit.source_urls("profile")
        self.assertEqual(
            profile_url,
            [
                f"https://huggingface.co/{fetch_lowbit.AUX}/resolve/{fetch_lowbit.AUX_REVISION}/"
                "lowbit/poly/profiles/heretic-v3-q4k-pure.prof"
            ],
        )
        self.assertEqual(
            fetch_lowbit.source_urls("heretic"),
            [
                f"https://huggingface.co/{fetch_lowbit.HERETIC}/resolve/{fetch_lowbit.HERETIC_REVISION}/"
                "Qwen4-35B-A3B-Uncensored-Heretic-v3-Q4_K_Pure-00001-of-00002.gguf"
            ],
        )

    def test_list_and_default_main_run_without_downloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "lowbit"
            stdout = io.StringIO()
            with patch.object(fetch_lowbit, "BASE", base), contextlib.redirect_stdout(stdout):
                self.assertEqual(fetch_lowbit.main(["--list"]), 0)
            listing = stdout.getvalue()
            for key in fetch_lowbit.DEFAULT_KEYS:
                self.assertIn(key, listing)
            self.assertIn("lowbit/poly/profiles/heretic-v3-q4k-pure.prof", listing)

            with (
                patch.object(fetch_lowbit, "BASE", base),
                patch.object(fetch_lowbit, "fetch") as fetch_mock,
            ):
                self.assertEqual(fetch_lowbit.main([]), 0)
            called = [call.args[0] for call in fetch_mock.call_args_list]
            self.assertEqual(called, list(fetch_lowbit.DEFAULT_KEYS))

    def test_no_precompiled_engine_or_runtime_download_keys(self):
        for key in ("poly", "t3-runtime"):
            self.assertNotIn(key, fetch_lowbit.FILES)
        stdout = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(fetch_lowbit, "BASE", Path(tmp) / "lowbit"),
            contextlib.redirect_stdout(stdout),
        ):
            self.assertEqual(fetch_lowbit.main(["--list"]), 0)
        self.assertNotIn("strata-poly", stdout.getvalue())
        self.assertNotIn("t3-runtime", stdout.getvalue())


class WindowsSourceBuildInvariants(unittest.TestCase):
    def test_build_info_path_prefers_windows_metadata_then_arch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "lowbit"
            native = base.parent / "native"
            native.mkdir(parents=True)
            engine_exe = base / "poly" / "qwen4-sm89.exe"
            fallback = native / "build-info.json"
            generic = native / "build-info-windows.json"
            arch = native / "build-info-windows-sm89.json"
            fallback.write_text("{}", encoding="utf-8")
            with (
                patch.object(engine, "BASE", base),
                patch.object(engine, "IS_WINDOWS", True),
                patch.object(engine, "detected_cuda_arch", return_value="sm89"),
                patch.object(engine, "executable", return_value=engine_exe),
            ):
                self.assertEqual(engine.build_info_path(), fallback)
                generic.write_text("{}", encoding="utf-8")
                self.assertEqual(engine.build_info_path(), generic)
                arch.write_text("{}", encoding="utf-8")
                self.assertEqual(engine.build_info_path(), arch)

    def test_windows_production_files_use_local_hashes_and_vision_existence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "lowbit"
            native = base.parent / "native"
            native.mkdir(parents=True)
            engine_exe = base / "poly" / "qwen4-sm89.exe"
            digest = "a" * 64
            (native / "build-info-windows.json").write_text(
                json.dumps({"installed_sha256": digest}), encoding="utf-8"
            )
            with (
                patch.object(engine, "BASE", base),
                patch.object(engine, "IS_WINDOWS", True),
                patch.object(engine, "detected_cuda_arch", return_value="sm89"),
                patch.object(engine, "executable", return_value=engine_exe),
            ):
                files = list(engine.production_files())
            self.assertIn((engine_exe, digest), files)
            self.assertIn((engine.VISION_ENGINE, None), files)
            self.assertFalse(any("cublas" in path.name for path, _ in files))

    def test_verify_package_checks_vision_existence_without_fixed_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runtime").mkdir()
            present = root / "present.gguf"
            present.write_bytes(b"x")
            nolegacy = root / "nolegacy.gguf"
            vision = root / "strata-vision.exe"
            vision.write_bytes(b"v1")

            def model_path(key):
                return nolegacy if key == "q4-ple" else present

            with (
                patch.object(engine, "BASE", root / "lowbit"),
                patch.object(engine, "model_path", side_effect=model_path),
                patch.object(engine, "production_files", return_value=[(vision, None)]),
                patch.object(engine, "repo_path", lambda rel: root / rel),
            ):
                engine.verify_package(full=True)
                vision.write_bytes(b"v2")
                engine.verify_package()
                vision.unlink()
                with self.assertRaises(FileNotFoundError):
                    engine.verify_package()

    def test_linux_production_files_check_vision_and_use_platform_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "lowbit"
            native = base.parent / "native"
            native.mkdir(parents=True)
            engine_exe = base / "poly" / "qwen4-sm89"
            vision = base / "poly" / "strata-vision"
            digest = "b" * 64
            (native / "build-info-linux.json").write_text(
                json.dumps({"installed_sha256": digest}), encoding="utf-8"
            )
            with (
                patch.object(engine, "BASE", base),
                patch.object(engine, "IS_WINDOWS", False),
                patch.object(engine, "detected_cuda_arch", return_value="sm89"),
                patch.object(engine, "executable", return_value=engine_exe),
                patch.object(engine, "VISION_ENGINE", vision),
            ):
                files = list(engine.production_files())
                self.assertEqual(engine.platform_build_info_path(), native / "build-info-linux.json")
            self.assertIn((vision, None), files)
            self.assertIn((engine_exe, digest), files)

    def test_build_info_ignores_historical_windows_binary_without_platform_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "lowbit"
            native = base.parent / "native"
            native.mkdir(parents=True)
            source = {
                "upstream": "u" * 40,
                "upstream_repo": "https://example.invalid/PolyStrata",
                "patch_path": "native/qwen4-sm89.patch",
                "patch_sha256": "c" * 64,
                "patched_tree": "d" * 40,
                "installed_path": "lowbit/poly/qwen4-sm89.exe",
                "installed_sha256": "e" * 64,
                "target_arch": "sm_89",
                "platform": "windows-x64",
            }
            (native / "build-info.json").write_text(json.dumps(source), encoding="utf-8")
            engine_exe = base / "poly" / "qwen4-sm89"
            with (
                patch.object(engine, "BASE", base),
                patch.object(engine, "IS_WINDOWS", False),
                patch.object(engine, "detected_cuda_arch", return_value="sm89"),
                patch.object(engine, "executable", return_value=engine_exe),
            ):
                self.assertIsNone(engine.platform_build_info_path())
                self.assertEqual(engine.build_info_path(), native / "build-info.json")
                info = engine.build_info()
                files = list(engine.production_files())
            self.assertEqual(info["upstream"], source["upstream"])
            self.assertNotIn("installed_sha256", info)
            self.assertNotIn("installed_path", info)
            self.assertFalse(any(path == engine_exe for path, _ in files))

    def test_available_requires_complete_runtime_and_second_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "lowbit"
            poly = base / "poly"
            profile = poly / "profiles" / engine.DEFAULT_PROFILE.name
            vision = poly / "strata-vision.exe"
            engine_exe = poly / "qwen4-sm89.exe"
            tokenizer_dir = root / "Qwen4-35B-A3B"
            tokenizer_files = [tokenizer_dir / name for name in engine.TOKENIZER_FILES]
            paths = [
                engine_exe,
                vision,
                profile,
                base / engine.FILES["vision"][1],
                base / engine.HERETIC_DIR / engine.FILES["heretic"][1],
                base / engine.HERETIC_DIR / engine.FILES["heretic-ple"][1],
                base / Path(engine.FILES["ple"][1]).name,
                base / "df2" / engine.FILES["df2"][1],
                base / "df2" / engine.FILES["df2-cfg"][1],
                poly / "draft_vocab.bin",
                *tokenizer_files,
            ]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            with (
                patch.object(engine, "BASE", base),
                patch.object(engine, "POLY", poly),
                patch.object(engine, "TOKENIZER_DIR", tokenizer_dir),
                patch.object(engine, "VISION_ENGINE", vision),
                patch.object(engine, "DEFAULT_PROFILE", profile),
                patch.object(engine, "IS_WINDOWS", True),
                patch.object(engine, "executable", return_value=engine_exe),
            ):
                self.assertTrue(engine.available("q4", "df2"))
                for path in (
                    vision,
                    base / engine.FILES["vision"][1],
                    tokenizer_files[0],
                    poly / "draft_vocab.bin",
                    base / Path(engine.FILES["ple"][1]).name,
                    base / engine.HERETIC_DIR / engine.FILES["heretic-ple"][1],
                ):
                    original = path.read_bytes()
                    path.unlink()
                    try:
                        self.assertFalse(engine.available("q4", "df2"), path)
                        missing = engine.missing_runtime_files("q4", "df2")
                        self.assertIn(path, missing)
                        self.assertIn("fetch_lowbit.py", engine.missing_runtime_message(missing))
                    finally:
                        path.write_bytes(original)


class CommunityBuildInvariants(unittest.TestCase):
    def test_template_is_a_valid_manifest(self):
        payload = json.loads((ROOT / "community-builds" / "TEMPLATE.json").read_text(encoding="utf-8"))
        self.assertEqual(lint_repo.community_manifest_problems(payload, filename="TEMPLATE.json", template=True), [])

    def test_manifest_validation_rejects_missing_artifact_hashes_and_insecure_urls(self):
        payload = json.loads((ROOT / "community-builds" / "TEMPLATE.json").read_text(encoding="utf-8"))
        payload["id"] = "linux-x64-sm89-test"
        payload["artifacts"]["engine"]["url"] = "http://example.invalid/engine"
        payload["artifacts"]["vision_encoder"]["sha256"] = "not-a-hash"
        problems = lint_repo.community_manifest_problems(
            payload, filename="linux-x64-sm89-test.json", template=False
        )
        self.assertTrue(any("sha256" in item for item in problems), problems)
        self.assertTrue(any("https URL" in item for item in problems), problems)


class LocalCliInvariants(unittest.TestCase):
    def test_active_api_key_reads_env_file_and_default_keys_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            keys = Path(tmp) / "api_keys.txt"
            keys.write_bytes("\ufeff# comment\nclient-key  # tenant=one\nsecond-key\n".encode("utf-8"))
            state = Path(tmp) / "service.json"
            with (
                patch.dict(os.environ, {"QWEN_API_KEYS_FILE": str(keys)}, clear=True),
                patch.object(local, "STATE", state),
            ):
                self.assertEqual(local._active_api_key(), "client-key")
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(local, "STATE", state),
                patch.object(local, "_api_keys_file", return_value=keys),
            ):
                self.assertEqual(local._active_api_key(), "client-key")
            with (
                patch.dict(os.environ, {"QWEN_API_KEY": "env-key"}, clear=True),
                patch.object(local, "STATE", state),
            ):
                self.assertEqual(local._active_api_key(), "env-key")

    def test_incomplete_notice_distinguishes_reasoning_only_and_partial_text(self):
        reasoning_only = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "reasoning": {"effort": "xhigh"},
            "usage": {
                "output_tokens": 167366,
                "output_tokens_details": {"reasoning_tokens": 167366},
            },
        }
        notice = local.incomplete_notice(reasoning_only, printed_text=False)
        self.assertIn("No final answer", notice)
        self.assertIn("not a server crash", notice)
        self.assertIn("--max-new", notice)
        self.assertIn("--effort", notice)
        self.assertIn("xhigh", notice)
        partial = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "reasoning": {"effort": "high"},
            "usage": {"output_tokens": 16384, "output_tokens_details": {"reasoning_tokens": 12000}},
        }
        notice = local.incomplete_notice(partial, printed_text=True)
        self.assertIn("partial", notice)
        self.assertIn("not a server crash", notice)

    def test_ask_and_chat_turn_report_reasoning_only_incomplete(self):
        response = {
            "id": "resp_incomplete",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "reasoning": {"effort": "high"},
            "usage": {
                "output_tokens": 16384,
                "output_tokens_details": {"reasoning_tokens": 16384},
            },
        }
        stream = io.BytesIO(
            b": processing\n\n"
            + b"data: " + json.dumps({"type": "response.incomplete", "response": response}).encode() + b"\n\n"
        )
        stderr = io.StringIO()
        args = types.SimpleNamespace(
            file=None,
            prompt="hello",
            effort=None,
            seed=None,
            greedy=False,
            max_new=None,
            show_reasoning=False,
        )
        with (
            patch.object(local.HTTP, "open", return_value=stream),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            local.ask(args)
        self.assertIn("No final answer", stderr.getvalue())
        self.assertIn("not a server crash", stderr.getvalue())

        stream = io.BytesIO(
            b": processing\n\n"
            + b"data: " + json.dumps({"type": "response.incomplete", "response": response}).encode() + b"\n\n"
        )
        stderr = io.StringIO()
        chat_args = types.SimpleNamespace(effort="high", max_new=None, show_reasoning=False)
        with (
            patch.object(local.HTTP, "open", return_value=stream),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            prior = local.chat_turn(chat_args, "hello", "chat-id", "resp_previous")
        self.assertEqual(prior, "resp_previous")
        self.assertIn("No final answer", stderr.getvalue())
        self.assertIn("not a server crash", stderr.getvalue())


class ClientExampleInvariants(unittest.TestCase):
    def test_client_defaults_and_incomplete_messages(self):
        import client_example

        args = client_example.build_parser().parse_args([])
        self.assertEqual(args.effort, "high")
        self.assertEqual(args.max_output_tokens, 16384)
        reasoning_only = types.SimpleNamespace(
            status="incomplete",
            incomplete_details=types.SimpleNamespace(reason="max_output_tokens"),
            reasoning=types.SimpleNamespace(effort="xhigh"),
            usage=types.SimpleNamespace(
                output_tokens=167366,
                output_tokens_details=types.SimpleNamespace(reasoning_tokens=167366),
            ),
        )
        notice = client_example.incomplete_message(reasoning_only, False)
        self.assertIn("No final answer", notice)
        self.assertIn("not a server failure", notice)
        self.assertIn("--max-output-tokens", notice)
        partial = types.SimpleNamespace(
            status="incomplete",
            incomplete_details=types.SimpleNamespace(reason="max_output_tokens"),
            reasoning=types.SimpleNamespace(effort="high"),
            usage=types.SimpleNamespace(
                output_tokens=16384,
                output_tokens_details=types.SimpleNamespace(reasoning_tokens=12000),
            ),
        )
        self.assertIn("partial", client_example.incomplete_message(partial, True))


class SourceBuildDocInvariants(unittest.TestCase):
    def test_linux_build_script_generates_full_metadata_from_source_info(self):
        text = (ROOT / "deploy" / "linux" / "build-engine.sh").read_text(encoding="utf-8")
        for token in (
            "build-info.json",
            "upstream_repo",
            "patch_path",
            "patch_sha256",
            "patched_tree",
            "vision_path",
            "vision_sha256",
            "installed_sha256",
        ):
            self.assertIn(token, text)
        self.assertNotIn("5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30", text)

    def test_cloudflared_config_has_no_personal_user_path(self):
        text = (ROOT / "deploy" / "cloudflared-config.yml").read_text(encoding="utf-8")
        self.assertIn("<YOUR_USER>", text)
        self.assertNotIn("MR", text)


if __name__ == "__main__":
    unittest.main()
