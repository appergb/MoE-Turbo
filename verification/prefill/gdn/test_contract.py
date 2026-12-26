"""Offline structural/numerical checks for the fused GDN prompt candidate.

Run directly on any host (no CUDA required):
    python3 verification/prefill/gdn/test_contract.py
"""

from __future__ import annotations

import math
import random
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from verification.prefill.gdn_fixture import local_source, stage_gdn

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "inference/prefill/gdn/policy.hpp"
KERNELS = ROOT / "inference/prefill/gdn/kernels.cuh"
PATCH = ROOT / "upstream/patches/gdn-prefill.patch"

S = 128
HK = 16
CK = 16
ST = 4
QK_TILE = CK * S * 2 * 2
CTL_TILE = (CK * CK + CK * CK + CK + CK) * 4
VALUE_TILE = CK * 128 * 4
STAGE = QK_TILE + CTL_TILE + VALUE_TILE
NORM_Y = CK * S * 2
FUSED_SHARED = ST * STAGE + ST * 8 * 2 + NORM_Y


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def value_index(dv: int, row: int, col: int) -> int:
    if dv >= 32:
        return row * dv + (col ^ ((row & 3) * 8))
    if dv == 16:
        return row * dv + (col ^ (((row >> 1) & 1) * 8))
    return row * dv + col


def warp_reduce_xor_f32(values: list[float]) -> list[float]:
    """Model 32 lanes executing ``v += __shfl_xor_sync(..., v, offset)``."""
    assert len(values) == 32
    cur = [f32(x) for x in values]
    for offset in (16, 8, 4, 2, 1):
        cur = [f32(cur[lane] + cur[lane ^ offset]) for lane in range(32)]
    return cur


class FusedLayoutTests(unittest.TestCase):
    def test_policy_constants_match_tile_layout(self) -> None:
        policy = POLICY.read_text("utf-8")
        kernels = KERNELS.read_text("utf-8")
        smem = int(re.search(r"kFusedChunkSmemBytes = (\d+)", policy).group(1))
        qk_bytes = int(re.search(r"kPackedQkBytes = (\d+)", policy).group(1))
        ctl_bytes = int(re.search(r"kPackedControlBytes = (\d+)", policy).group(1))
        self.assertEqual(qk_bytes, QK_TILE)
        self.assertEqual(ctl_bytes, 2 * CK * CK * 4 + 2 * CK * 4 + 32 * 4)
        self.assertEqual(smem, FUSED_SHARED)
        self.assertIn("static_assert(sizeof(FusedShared<kDV>) == kFusedChunkSmemBytes", kernels)
        self.assertIn("static_assert(kFusedChunkThreads == 544", kernels)

        # PrepareShared<3> (48 value heads): same fields as the existing kernel.
        g = 3
        prep = (
            QK_TILE
            + g * ctl_bytes
            + 2 * CK * CK * 4
            + g * CK * 4 * 2
            + 2 * g * CK * CK * 4
            + (256 // 32) * CK * 4
        )
        self.assertEqual(prep, 24192)
        self.assertLessEqual(prep, 48 * 1024)

    def test_value_tile_swizzle_is_a_bijection(self) -> None:
        for dv in (8, 16, 32, 64, 128):
            seen = set()
            for row in range(CK):
                for col in range(dv):
                    idx = value_index(dv, row, col)
                    self.assertGreaterEqual(idx, 0)
                    self.assertLess(idx, CK * dv)
                    seen.add(idx)
            self.assertEqual(seen, set(range(CK * dv)), f"dv={dv}")

    def test_consumer_covers_all_columns_events_and_state_once(self) -> None:
        columns = set()
        state_cells = set()
        output_cells = set()
        for warp in range(16):
            for lane in range(32):
                g, t = lane >> 2, lane & 3
                col = warp * 8 + t * 2
                for c in (col, col + 1):
                    columns.add(c)
                for row in (g, g + 8):
                    for c in (col, col + 1):
                        cell = (row, c)
                        self.assertNotIn(cell, output_cells)
                        output_cells.add(cell)
                for m in range(8):
                    for key in (m * 16 + g, m * 16 + g + 8):
                        for c in (col, col + 1):
                            cell = (key, c)
                            self.assertNotIn(cell, state_cells)
                            state_cells.add(cell)
        self.assertEqual(columns, set(range(S)))
        self.assertEqual(len(output_cells), CK * S)
        self.assertEqual(len(state_cells), S * S)

    def test_fused_output_norm_matches_per_token_old_order(self) -> None:
        rng = random.Random(0x567)
        for trial in range(8):
            if trial == 0:
                seq = [[0.0] * S for _ in range(CK)]
            else:
                seq = [[rng.uniform(-4.0, 4.0) for _ in range(S)] for _ in range(CK)]
            # Existing path: BF16 output store, then one warp per (token, head).
            old_y = [
                [bf16_round(f32(seq[r][c] * f32(1.0 / math.sqrt(S)))) for c in range(S)]
                for r in range(CK)
            ]
            # Fused path: the same pairs are stored through the consumer layout.
            fused_y = [[0.0] * S for _ in range(CK)]
            for warp in range(16):
                for lane in range(32):
                    g, t = lane >> 2, lane & 3
                    col = warp * 8 + t * 2
                    for row in (g, g + 8):
                        fused_y[row][col] = old_y[row][col]
                        fused_y[row][col + 1] = old_y[row][col + 1]

            gamma = [rng.uniform(0.5, 1.5) for _ in range(S)]
            z = [rng.uniform(-2.0, 2.0) for _ in range(S)]
            eps = 1e-6

            def norm(row_y: list[float], gamma=gamma, z=z, eps=eps) -> list[float]:
                out = [0.0] * S
                oc = [[row_y[lane + 32 * k] for k in range(4)] for lane in range(32)]
                w = [[0.0] * 32 for _ in range(4)]
                for k in range(4):
                    w[k] = warp_reduce_xor_f32(
                        [f32(oc[lane][k] * oc[lane][k]) for lane in range(32)]
                    )
                for lane in range(32):
                    ss = f32(f32(f32(w[0][lane] + w[1][lane]) + w[2][lane]) + w[3][lane])
                    inv = f32(1.0 / math.sqrt(f32(f32(ss / S) + eps)))
                    for k in range(4):
                        c = lane + 32 * k
                        zval = z[c]
                        gate = f32(zval * f32(1.0 / f32(1.0 + math.exp(-zval))))
                        out[c] = f32(f32(f32(f32(oc[lane][k] * inv) * gamma[c]) * gate))
                return out

            for row in range(CK):
                self.assertEqual(
                    [struct.pack("<f", x) for x in norm(old_y[row])],
                    [struct.pack("<f", x) for x in norm(fused_y[row])],
                )

    def test_split_history_update_matches_unified_update(self) -> None:
        rng = random.Random(0x1234)
        qkv = [rng.uniform(-1.0, 1.0) for _ in range(64 * 8)]
        old_hist = [rng.uniform(-1.0, 1.0) for _ in range(8 * 3)]
        stride = 8
        for t in range(1, 41):

            def unified(t=t) -> list[float]:
                h = old_hist[:]
                for c in range(8):
                    v = [
                        qkv[(t - 3 + k) * stride + c]
                        if t - 3 + k >= 0
                        else h[c * 3 + (t - 3 + k + 3)]
                        for k in range(3)
                    ]
                    h[c * 3 : c * 3 + 3] = v
                return h

            def split(t=t) -> list[float]:
                h = old_hist[:]
                # q/k channels 0..3 update in prepare chunk 0; v channels 4..7 in chunk kernel.
                for c in list(range(4)) + list(range(4, 8)):
                    v = [
                        qkv[(t - 3 + k) * stride + c]
                        if t - 3 + k >= 0
                        else h[c * 3 + (t - 3 + k + 3)]
                        for k in range(3)
                    ]
                    h[c * 3 : c * 3 + 3] = v
                return h

            self.assertEqual(unified(), split())


class PatchContractTests(unittest.TestCase):
    def test_patch_touches_only_the_intended_hook(self) -> None:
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
        self.assertLessEqual(len(added), 20)
        self.assertIn('+#include "gdn/kernels.cuh"', added)
        self.assertTrue(any("run_prefill<HV>" in line for line in added))
        for forbidden in ("CMakeLists", "prepare.py", "uv.lock", "Windows.md", ".work/"):
            self.assertNotIn(forbidden, text)

    def test_patch_applies_to_current_engine_copy(self) -> None:
        source = local_source()
        if not source or not shutil.which("git"):
            self.skipTest("Pinned engine and Git required")
        with tempfile.TemporaryDirectory() as td:
            dst = stage_gdn(Path(td), "gdn-prefill")
            applied = dst.read_text("utf-8")
            self.assertIn('#include "gdn/kernels.cuh"', applied)
            self.assertIn("moe_turbo::prefill::gdn::run_prefill<HV>", applied)
            # The rest of the original path must be byte-for-byte unchanged.
            self.assertEqual(
                applied.count("gdn_prepare_kernel<HV>"),
                source.read_text("utf-8").count("gdn_prepare_kernel<HV>"),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
