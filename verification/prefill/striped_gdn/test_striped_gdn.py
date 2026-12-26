"""Offline structural/numerical checks for the striped GDN prefill candidate.

Run with python -m pytest verification/prefill/striped_gdn.
All temporary files are created under .work/striped-gdn-work/.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import unittest
from pathlib import Path

from verification.prefill.gdn_fixture import local_source, stage_gdn

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/striped-gdn-work"
BASELINE = local_source()
POLICY = ROOT / "inference/prefill/striped_gdn/policy.hpp"
KERNELS = ROOT / "inference/prefill/striped_gdn/kernels.cuh"
PATCH = ROOT / "upstream/patches/gdn-striped.patch"

S = 128
HK = 16
CK = 16
QK_BYTES = 8192
CTL_BYTES = 2304


class KernelReuseTests(unittest.TestCase):
    def test_header_defines_only_prepare_and_outnorm_kernels(self) -> None:
        text = KERNELS.read_text("utf-8")
        self.assertEqual(len(re.findall(r"\b__global__\b", text)), 2)
        self.assertIn("striped_gdn_prepare_kernel", text)
        self.assertIn("striped_gdn_out_norm_hist_kernel", text)
        self.assertIn("launch_chunk_dv<HV, 32>", text)
        self.assertIn("pick_stripe(HV, sms)", text)
        self.assertNotIn("gdn_chunk_kernel(", text)  # no duplicate recurrence kernel
        self.assertNotIn("cp.async", re.sub(r"//.*", "", text))
        self.assertNotIn("mbarrier", re.sub(r"//.*", "", text))

    def test_gate_formula_matches_baseline_gates_kernel(self) -> None:
        kernels = KERNELS.read_text("utf-8")
        self.assertIn("const float vg = a_val + dt[head];", kernels)
        self.assertIn("g = (vg > 20.0f ? vg : log1pf(__expf(vg))) * ssm_a[head];", kernels)
        self.assertIn("sm.beta[j][i] = 1.0f / (1.0f + __expf(-b_val));", kernels)
        if BASELINE:
            base = BASELINE.read_text("utf-8")
            self.assertIn("const float v = a_val + dt[h];", base)
            self.assertIn("gate_out[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];", base)
            self.assertIn("beta_out[i] = 1.0f / (1.0f + __expf(-b_val));", base)

    def test_norm_reduction_order_and_formula_are_preserved(self) -> None:
        kernels = KERNELS.read_text("utf-8")
        required = [
            "oc[k] = __bfloat162float(y[y_base + lane + 32 * k]);",
            "float sp = oc[k] * oc[k];",
            "for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);",
            "const float ss = w[0] + w[1] + w[2] + w[3];",
            "const float inv = rsqrtf(ss / (float) S + eps);",
            "out[y_base + col] = oc[k] * inv * gamma[col] * g;",
        ]
        for line in required:
            self.assertIn(line, kernels)
            if BASELINE:
                self.assertIn(line, BASELINE.read_text("utf-8"))

    def test_history_update_has_unique_owner_per_channel(self) -> None:
        kernels = KERNELS.read_text("utf-8")
        self.assertIn("const int64_t total = (int64_t) gridDim.x * blockDim.x;", kernels)
        self.assertIn(
            "for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < C; c += total) {",
            kernels,
        )
        self.assertIn("const int64_t tt = (int64_t) T - 3 + k;", kernels)
        self.assertIn(
            "v[k] = tt >= 0 ? qkv[tt * qkv_stride + c] : hist[c * 3 + (int) (tt + 3)];", kernels
        )
        # Stores appear after all three loads in source order.
        load_pos = kernels.index("v[k] = tt >= 0 ?")
        store_pos = kernels.index("hist[c * 3 + 0] = v[0];")
        self.assertLess(load_pos, store_pos)

        # Model the flattened-grid loop and verify a strict one-writer partition
        # for the priority rows and both real head counts.
        for hv in (32, 48):
            C = 2 * HK * S + hv * S
            for rows in (1, 3, 15, 16, 17, 31, 33, 1023, 1024, 1025, 2049):
                total = rows * 512
                owners = {}
                for gtid in range(total):
                    c = gtid
                    while c < C:
                        self.assertNotIn(c, owners)
                        owners[c] = gtid
                        c += total
                self.assertEqual(len(owners), C, f"missing channel hv={hv} rows={rows}")
                self.assertEqual(set(owners), set(range(C)))

    def test_work_layout_matches_baseline_formula(self) -> None:
        policy = POLICY.read_text("utf-8")
        self.assertEqual(int(re.search(r"kPackedQkBytes = (\d+)", policy).group(1)), QK_BYTES)
        self.assertEqual(int(re.search(r"kPackedControlBytes = (\d+)", policy).group(1)), CTL_BYTES)
        self.assertIn("legacy_work_bytes(", policy)

    def test_explicit_selection_cannot_leak_between_requests(self) -> None:
        from inference.execute.polystrata import environment
        from inference.placement.plan import Plan

        striped = "MOE_TURBO_GDN_STRIPED"
        fused = "MOE_TURBO_GDN_PREFILL"
        self.assertNotIn(striped, environment(Plan(), {striped: "1"}))
        activated = environment(Plan(experiments=["gdn-striped"]), {fused: "1"})
        self.assertNotIn(fused, activated)
        self.assertEqual(activated[striped], "1")
        with self.assertRaisesRegex(ValueError, "one GDN"):
            Plan(experiments=["gdn-prefill", "gdn-striped"])

    def test_stripe_selection_matches_baseline_table_values(self) -> None:
        policy = POLICY.read_text("utf-8")
        for item in (
            "{8, 2, 463, 621}",
            "{16, 2, 486, 812}",
            "{32, 2, 530, 912}",
            "{64, 1, 884, 884}",
        ):
            self.assertIn(item, policy)


class PatchContractTests(unittest.TestCase):
    def test_patch_only_touches_the_internal_hook(self) -> None:
        text = PATCH.read_text("utf-8")
        targets = re.findall(r"^\+\+\+ b/(.+)$", text, re.MULTILINE)
        self.assertEqual(targets, ["engine/src/poly/qwen4_gdn_prompt.cu"])
        added = [
            line
            for line in text.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        removed = [
            line
            for line in text.splitlines()
            if line.startswith("-") and not line.startswith("---")
        ]
        self.assertEqual(removed, [])
        self.assertLessEqual(len(added), 30)
        self.assertIn('+#include "striped_gdn/policy.hpp"', added)
        self.assertIn('+#include "striped_gdn/kernels.cuh"', added)
        self.assertTrue(any("striped_gdn_run_prefill<HV>" in line for line in added))
        added_text = "\n".join(added)
        for forbidden in (
            "CMakeLists",
            "prepare.py",
            "uv.lock",
            "Windows.md",
            ".work/",
            "qwen4_kernels.hpp",
        ):
            self.assertNotIn(forbidden, added_text)

    def test_patch_orders_branch_before_legacy(self) -> None:
        if not BASELINE or not shutil.which("git"):
            self.skipTest("Pinned engine and Git required")
        WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            dst = stage_gdn(Path(td), "gdn-striped")
            applied = dst.read_text("utf-8")
            new_pos = applied.index("striped_gdn_run_prefill<HV>")
            old_pos = applied.index("moe_turbo::prefill::gdn::run_prefill<HV>")
            self.assertLess(
                new_pos, old_pos, "new striped branch must be attempted before legacy candidate"
            )
            self.assertEqual(
                applied.count("gdn_prepare_kernel<HV>"),
                BASELINE.read_text("utf-8").count("gdn_prepare_kernel<HV>"),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
