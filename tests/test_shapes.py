"""CPU tests for the shape rule and the static kernel configuration helpers."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from mega_up import supports_shape, unsupported_shape_reason

REPO = Path(__file__).resolve().parents[1]
HAS_CUTLASS = importlib.util.find_spec("cutlass") is not None
CUOBJDUMP = shutil.which("cuobjdump")


class ShapeRuleTest(unittest.TestCase):
    def test_head_dim_128_models(self) -> None:
        # (heads, UP) pairs with head_dim 128 that a Ulysses group can run.
        for heads in (12, 16, 20, 24, 28, 32, 40, 48, 64):
            for up in (2, 4, 8):
                if heads % up:
                    continue
                hidden = heads * 128
                with self.subTest(hidden=hidden, up=up):
                    self.assertTrue(supports_shape(hidden, up))

    def test_odd_number_of_256_column_tiles(self) -> None:
        for hidden in (1280, 2304, 3328, 4864):
            with self.subTest(hidden=hidden):
                self.assertTrue(supports_shape(hidden, 2))

    def test_rejections_name_the_violated_constraint(self) -> None:
        cases = {
            (4096, 3): "UP must be one of",
            (4096, 16): "UP must be one of",
            (2049, 2): "divisible by UP",
            (1920, 2): "multiple of 256",
            (1536, 8): "head shard",
            (1280, 8): "head shard",
            (0, 2): "positive",
        }
        for (hidden, up), message in cases.items():
            with self.subTest(hidden=hidden, up=up):
                reason = unsupported_shape_reason(hidden, up)
                self.assertIsNotNone(reason)
                self.assertIn(message, reason)
                self.assertFalse(supports_shape(hidden, up))


@unittest.skipUnless(HAS_CUTLASS, "requires nvidia-cutlass-dsl")
class PeerWriteRotationTest(unittest.TestCase):
    def test_each_rank_starts_in_its_own_column_block(self) -> None:
        from mega_up.kernels.peer_write_gemm import PEER_TILE_N, peer_n_rotation

        for hidden, up in ((2048, 8), (3072, 4), (4096, 2), (5120, 8), (2304, 2)):
            n_tiles = -(-hidden // PEER_TILE_N)
            shard = hidden // up
            starts = [peer_n_rotation(rank, up, hidden, PEER_TILE_N) for rank in range(up)]
            with self.subTest(hidden=hidden, up=up):
                self.assertEqual(starts, sorted(starts))
                for rank, start in enumerate(starts):
                    self.assertTrue(0 <= start < n_tiles)
                    # The first visited tile overlaps the rank's own shard.
                    first, last = start * PEER_TILE_N, (start + 1) * PEER_TILE_N
                    self.assertLess(first, (rank + 1) * shard)
                    self.assertGreater(last, rank * shard)


@unittest.skipUnless(HAS_CUTLASS, "requires nvidia-cutlass-dsl")
class PullConfigurationTest(unittest.TestCase):
    def setUp(self) -> None:
        from mega_up.kernels import headshard_pull_gemm

        self.kernel = headshard_pull_gemm

    def test_lane_width_tiles_the_shard(self) -> None:
        select = self.kernel._select_pull_elements_per_lane
        self.assertEqual(select(2048), 16)
        self.assertEqual(select(1280), 8)
        self.assertEqual(select(640), 4)
        self.assertEqual(select(2048, arch_major=9), 8)
        self.assertEqual(select(640, arch_major=9), 4)
        for shard in range(128, 8193, 128):
            with self.subTest(shard=shard):
                elements = select(shard)
                self.assertIn(elements, (4, 8, 16))
                self.assertEqual(shard % (32 * elements), 0)
                sm90_elems = select(shard, arch_major=9)
                self.assertIn(sm90_elems, (4, 8))
                self.assertEqual(shard % (32 * sm90_elems), 0)

    def test_ticket_size_follows_the_shard_width(self) -> None:
        rows = self.kernel._vector_pull_rows_per_ticket
        self.assertEqual(rows(8, 128), 16)
        self.assertEqual(rows(8, 256), 16)
        self.assertEqual(rows(8, 384), 8)
        self.assertEqual(rows(8, 1280), 8)
        self.assertEqual(rows(8, 1408), 4)
        self.assertEqual(rows(8, 3072), 4)
        self.assertEqual(rows(4, 640), 4)

    def test_column_chunks_bound_the_registers(self) -> None:
        chunks = self.kernel._pull_column_chunks
        limit = self.kernel.PULL_MAX_ELEMENTS_IN_FLIGHT
        self.assertEqual(chunks(3072, 4), 1)
        self.assertEqual(chunks(4096, 4), 2)
        self.assertEqual(chunks(1280, 8), 1)
        for shard in range(128, 16385, 128):
            for rows_in_flight in (4, 8, 16):
                count = chunks(shard, rows_in_flight)
                chunk = shard // count
                with self.subTest(shard=shard, rows=rows_in_flight):
                    self.assertEqual(shard % count, 0)
                    self.assertEqual(chunk % 128, 0)
                    self.assertTrue(rows_in_flight * chunk <= limit or chunk == 128)
        with self.assertRaises(ValueError):
            chunks(200, 4)

    def test_sm90_ticket_rows_and_wide_column_chunks(self) -> None:
        ticket_bytes = self.kernel.PULL_TICKET_BYTES_SM90
        coop_rows = self.kernel._cooperative_rows_per_ticket
        self.assertEqual(ticket_bytes, 8192)
        self.assertEqual(
            [coop_rows(k, ticket_bytes=ticket_bytes) for k in (1024, 2048, 4096)],
            [4, 2, 1],
        )
        max_row_elems = self.kernel.WARP_SIZE * self.kernel.PULL_LANE_ELEMENTS_IN_FLIGHT_SM90
        self.assertEqual(max_row_elems, 4096)
        chunks = self.kernel._pull_column_chunks
        self.assertEqual(
            [chunks(s, 1, max_row_elems) for s in (4096, 4224, 4352, 4736, 5120, 8192)],
            [1, 3, 2, 37, 2, 2],
        )
        for shard in range(4224, 16385, 128):
            count = chunks(shard, 1, max_row_elems)
            chunk_k = shard // count
            with self.subTest(shard=shard):
                self.assertGreaterEqual(count, 2)
                self.assertEqual(shard % count, 0)
                self.assertEqual(chunk_k % 128, 0)
                self.assertLessEqual(chunk_k, max_row_elems)
                elems = self.kernel._select_pull_elements_per_lane(chunk_k, arch_major=9)
                self.assertIn(elems, (4, 8))
                self.assertEqual(chunk_k % (32 * elems), 0)


_SM90_COMPILE_GATE_CASES: tuple[tuple[str, dict[str, int | bool | str]], ...] = (
    ("pw_up8_shard640_bias", {"kind": "pw", "up": 8, "shard_n": 640, "has_bias": True, "has_d": False}),
    ("pw_up2_shard128_hasD", {"kind": "pw", "up": 2, "shard_n": 128, "has_bias": True, "has_d": True}),
    ("pull_up8_k5120_64b", {"kind": "pull", "up": 8, "n": 5120, "k": 5120, "has_bias": True}),
    ("pull_up2_odd_n_wide4736", {"kind": "pull", "up": 2, "n": 2304, "k": 9472, "has_bias": False}),
    ("pull_up2_wide8192_128b", {"kind": "pull", "up": 2, "n": 4096, "k": 16384, "has_bias": True}),
)

# Subprocess worker: cutlass reads CUTE_DSL_ARCH/KEEP_PTX/DUMP_DIR at import time.
_SM90_COMPILE_GATE_WORKER = r"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cutlass.cute as cute
from cutlass import BFloat16

from mega_up.kernels.headshard_pull_gemm import (
    PULL_LANE_ELEMENTS_IN_FLIGHT_SM90,
    PULL_TICKET_BYTES_SM90,
    WARP_SIZE,
    _compile_framework_pull,
    _cooperative_rows_per_ticket,
    _pull_column_chunks,
    _select_pull_elements_per_lane,
)
from mega_up.kernels.peer_write_gemm import (
    PEER_CLUSTER_M,
    PEER_CLUSTER_N,
    PEER_TILE_N,
    RoundingMode,
    _compile_peer_write,
)

cases = json.loads(sys.argv[1])
dump_dir = Path(sys.argv[2])
orig_compile = cute.compile
captured: dict[str, int] = {}


def wrapped_compile(op, *args, **kwargs):
    res = orig_compile(op, *args, **kwargs)
    captured.update(
        ab_stage=int(op.ab_stage),
        dynamic_smem=int(op.shared_storage.size_in_bytes()),
    )
    return res


def extract_metric(pattern: str, text: str) -> int:
    match = re.search(pattern, text)
    return int(match.group(1)) if match else -1


cute.compile = wrapped_compile
cuobjdump = shutil.which("cuobjdump")
reports: dict[str, dict[str, object]] = {}
for case_id, spec in cases:
    for path in dump_dir.iterdir():
        if path.is_file():
            path.unlink()
    captured.clear()
    if spec["kind"] == "pw":
        has_d = bool(spec["has_d"])
        _compile_peer_write(
            BFloat16,
            BFloat16,
            BFloat16 if has_d else None,
            BFloat16,
            "k",
            "k",
            "n" if has_d else None,
            "n",
            (128, PEER_TILE_N),
            (PEER_CLUSTER_M, PEER_CLUSTER_N, 1),
            False,
            True,
            False,
            (9, 0),
            RoundingMode.RN,
            int(spec["up"]),
            int(spec["shard_n"]),
            bool(spec["has_bias"]),
        )
    else:
        up, n, k = int(spec["up"]), int(spec["n"]), int(spec["k"])
        shard_k = k // up
        rows = _cooperative_rows_per_ticket(k, ticket_bytes=PULL_TICKET_BYTES_SM90)
        max_row = WARP_SIZE * PULL_LANE_ELEMENTS_IN_FLIGHT_SM90
        chunks = _pull_column_chunks(shard_k, 1, max_row) if shard_k > max_row else 1
        elems = _select_pull_elements_per_lane(shard_k // chunks, arch_major=9)
        _compile_framework_pull(0, up, n, k, rows, elems, bool(spec["has_bias"]), (9, 0), False)
    cubins = sorted(dump_dir.glob("*.cubin"))
    ptxs = sorted(dump_dir.glob("*.ptx"))
    assert cubins and ptxs, f"{case_id}: missing cubin/ptx in {dump_dir}"
    res_out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubins[0])],
        stderr=subprocess.STDOUT,
        text=True,
    )
    ptx = ptxs[0].read_text(errors="replace")
    reports[case_id] = {
        "reg": extract_metric(r"REG:(\d+)", res_out),
        "stack": extract_metric(r"STACK:(\d+)", res_out),
        "local": extract_metric(r"LOCAL:(\d+)", res_out),
        "static_shared": extract_metric(r"SHARED:(\d+)", res_out),
        "wgmma": len(re.findall(r"\bwgmma\.mma_async\b", ptx)),
        "bad_sm100": len(re.findall(r"tcgen05|clusterlaunchcontrol", ptx)),
        "ld_v8": len(re.findall(r"ld\.global\.[a-z0-9_.:]*v8\.(?:b32|u32)", ptx)),
        "st_async_dsm": len(re.findall(r"st\.async\.shared::cluster", ptx)),
        "setmax": sorted(
            {re.sub(r"\s+", " ", m) for m in re.findall(r"setmaxnreg\.[^\n;]+;", ptx)}
        ),
        **captured,
    }
print("[COMPILE_GATE_JSON] " + json.dumps(reports, sort_keys=True), flush=True)
"""


@unittest.skipUnless(HAS_CUTLASS, "requires nvidia-cutlass-dsl")
class Sm90ConfigurationTest(unittest.TestCase):
    def test_arch_dispatch_and_standalone_import(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-c", "import mega_up.kernels._gemm_sm90 as m; assert m.PeerWriteGemmSm90.arch == 90"],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

        from mega_up.kernels._gemm_sm90 import PeerWriteGemmSm90
        from mega_up.kernels.headshard_pull_gemm import (
            PULL_CLS, HeadShardPullGemm, HeadShardPullGemmSm90,
        )
        from mega_up.kernels.peer_write_gemm import PeerWriteGemm, _peer_write_cls

        self.assertIs(_peer_write_cls(9), PeerWriteGemmSm90)
        self.assertIs(_peer_write_cls(10), PeerWriteGemm)
        self.assertIs(_peer_write_cls(11), PeerWriteGemm)
        self.assertEqual(PULL_CLS, {9: HeadShardPullGemmSm90, 10: HeadShardPullGemm, 11: HeadShardPullGemm})
        self.assertEqual((PeerWriteGemmSm90.arch, HeadShardPullGemmSm90.arch), (90, 90))
        self.assertEqual((PeerWriteGemm.arch, HeadShardPullGemm.arch), (100, 100))

    def test_persistent_gemm_sm90_guards_and_register_pool_64512(self) -> None:
        import cutlass
        from mega_up.kernels._gemm_sm90 import PeerWriteGemmSm90, PersistentGemmSm90

        self.assertEqual(
            256 * PersistentGemmSm90.num_regs_mma_peer_write + 128 * PersistentGemmSm90.num_regs_load_peer_write,
            64_512,
        )
        self.assertEqual(
            256 * PersistentGemmSm90.num_regs_mma_pull + 128 * PersistentGemmSm90.num_regs_load_pull,
            64_512,
        )
        PersistentGemmSm90(cutlass.Float32, cutlass.BFloat16, (128, 256), (2, 1, 1))
        with self.assertRaises(AssertionError):
            PersistentGemmSm90(cutlass.Float32, cutlass.BFloat16, (128, 256), (2, 1, 1), use_clc_persistence=True)
        with self.assertRaises(AssertionError):
            PersistentGemmSm90(cutlass.Float32, cutlass.BFloat16, (256, 256), (2, 1, 1))

        class OverflowPullSm90(PeerWriteGemmSm90):
            num_regs_mma_pull = 200
            num_regs_load_pull = 112

        with self.assertRaisesRegex(AssertionError, "setmaxnreg budget overflow"):
            OverflowPullSm90(cutlass.Float32, cutlass.BFloat16, (128, 256), (1, 2, 1))

    def test_sm90_pull_trace_and_cluster_dispatch(self) -> None:
        from mega_up.kernels import headshard_pull_gemm as pull_mod

        pull_mod._compile_framework_pull.cache_clear()
        with self.assertRaisesRegex(ValueError, "MEGA_UP_PULL_TRACE is not supported on SM90"):
            pull_mod._compile_framework_pull(0, 2, 2048, 2048, 2, 8, False, (9, 0), True)

        ops: list[object] = []

        def fake_compile(op: object, *_args: object, **_kwargs: object):
            op.ab_stage = op.epi_stage = 4
            ops.append(op)
            return lambda *_a, **_kw: None

        try:
            with mock.patch.object(pull_mod.cute, "compile", side_effect=fake_compile):
                _, _, _, cs_even = pull_mod._compile_framework_pull(0, 2, 2048, 2048, 2, 8, False, (9, 0), False)
                _, _, _, cs_odd = pull_mod._compile_framework_pull(0, 2, 2304, 2048, 2, 8, False, (9, 0), False)
            self.assertEqual((cs_even, cs_odd), (2, 1))
            self.assertEqual([op.cluster_shape_mnk for op in ops], [(1, 2, 1), (1, 1, 1)])
            self.assertTrue(all(isinstance(op, pull_mod.HeadShardPullGemmSm90) and not op.help_scheduler for op in ops))
        finally:
            pull_mod._compile_framework_pull.cache_clear()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for host tensor-guard mocks")
    def test_sm90_host_contract_guards(self) -> None:
        from mega_up.kernels import headshard_pull_gemm as pull_mod
        from mega_up.kernels import peer_write_gemm as pw_mod

        dev = torch.device("cuda", 0)
        b = torch.empty((1, 512, 256), dtype=torch.bfloat16, device=dev)
        peers = tuple(torch.empty((1, 16, 256), dtype=torch.bfloat16, device=dev) for _ in range(2))
        with mock.patch.object(pw_mod, "get_device_capacity", return_value=(9, 0)):
            with self.assertRaisesRegex(ValueError, "STATIC persistence"):
                pw_mod.make_peer_write_launch(b, None, peers, a_shape=(1, 16, 256), is_dynamic_persistent=True)
        with mock.patch.object(pw_mod, "get_device_capacity", return_value=(10, 0)):
            with self.assertRaisesRegex(ValueError, "is_dynamic_persistent=True"):
                pw_mod.make_peer_write_launch(b, None, peers, a_shape=(1, 16, 256), is_dynamic_persistent=False)

        recorded: list[tuple[tuple[int, ...], bool, tuple[int, int]]] = []

        def record_peer_write(*args: object):
            recorded.append((args[8], args[12], args[13]))
            return lambda *_x, **_k: None

        with (
            mock.patch.object(pw_mod, "_compile_peer_write", side_effect=record_peer_write),
            mock.patch.object(pw_mod, "get_max_active_clusters", return_value=66),
        ):
            for cap in ((9, 0), (10, 0)):
                with mock.patch.object(pw_mod, "get_device_capacity", return_value=cap):
                    pw_mod.make_peer_write_launch(b, None, peers, a_shape=(1, 16, 256))
        self.assertEqual(recorded, [((128, 256), False, (9, 0)), ((256, 256), True, (10, 0))])

        peer_table = torch.zeros((2,), dtype=torch.uint64, device=dev)
        dy = torch.empty((16, 2048), dtype=torch.bfloat16, device=dev)
        seen_cs: list[int] = []

        def record_clusters(cluster_size: int, **_kwargs: object) -> int:
            seen_cs.append(cluster_size)
            return 132 // cluster_size

        with mock.patch.object(pull_mod, "get_device_capacity", return_value=(9, 0)):
            w2304 = torch.empty((2304, 2048), dtype=torch.bfloat16, device=dev)
            o2304 = torch.empty((16, 2304), dtype=torch.bfloat16, device=dev)
            with self.assertRaisesRegex(ValueError, "requires SM100/SM110"):
                pull_mod.compile_headshard_pull_gemm(peer_table, w2304, o2304, dy, logical_m=16, rank=0, up=2, implementation="legacy")
            with mock.patch.dict(os.environ, {"MEGA_UP_PULL_IMPL": "legacy"}):
                with self.assertRaisesRegex(ValueError, "requires SM100/SM110"):
                    pull_mod.compile_headshard_pull_gemm(peer_table, w2304, o2304, dy, logical_m=16, rank=0, up=2)
            with mock.patch.dict(os.environ, {"MEGA_UP_PULL_TRACE": "1"}):
                with self.assertRaisesRegex(ValueError, "MEGA_UP_PULL_TRACE is not supported on SM90"):
                    pull_mod.compile_headshard_pull_gemm(peer_table, w2304, o2304, dy, logical_m=16, rank=0, up=2)
            for n, expected_cs in ((2048, 2), (2304, 1)):
                w = torch.empty((n, 2048), dtype=torch.bfloat16, device=dev)
                o = torch.empty((16, n), dtype=torch.bfloat16, device=dev)
                with (
                    mock.patch.object(pull_mod, "_compile_framework_pull", return_value=(lambda *_a, **_k: None, 4, 4, expected_cs)),
                    mock.patch.object(pull_mod, "get_max_active_clusters", side_effect=record_clusters),
                ):
                    compiled = pull_mod.compile_headshard_pull_gemm(peer_table, w, o, dy, logical_m=16, rank=0, up=2)
                    self.assertFalse(compiled.enable_clc)
                    self.assertTrue(compiled.enable_setmaxnreg)
        self.assertEqual(seen_cs, [2, 1])

    @unittest.skipUnless(
        CUOBJDUMP is not None and torch.cuda.is_available(),
        "requires cuobjdump and CUDA toolkit for sm_90a compile gate",
    )
    def test_sm90a_compile_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="megaup_sm90_gate_") as tmp:
            env = {
                **os.environ,
                "PYTHONPATH": str(REPO),
                "CUTE_DSL_ARCH": "sm_90a",
                "CUTE_DSL_KEEP_PTX": "1",
                "CUTE_DSL_KEEP_CUBIN": "1",
                "CUTE_DSL_DUMP_DIR": tmp,
            }
            completed = subprocess.run(
                [sys.executable, "-c", _SM90_COMPILE_GATE_WORKER, json.dumps(_SM90_COMPILE_GATE_CASES), tmp],
                cwd=REPO, env=env, capture_output=True, text=True, timeout=180,
            )
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 0, output[-4000:])
        marker = "[COMPILE_GATE_JSON] "
        lines = [line for line in completed.stdout.splitlines() if line.startswith(marker)]
        self.assertTrue(lines, output[-2000:])
        reports = json.loads(lines[-1][len(marker):])
        for case_id, spec in _SM90_COMPILE_GATE_CASES:
            rep = reports[case_id]
            with self.subTest(case=case_id):
                self.assertTrue(0 < rep["reg"] <= 168, rep)
                self.assertEqual((rep["stack"], rep["local"]), (0, 0), rep)
                self.assertTrue(0 < rep["dynamic_smem"] <= 232_448, rep)
                self.assertLessEqual(rep["static_shared"] + rep["dynamic_smem"], 232_448, rep)
                self.assertEqual((rep["bad_sm100"], rep["st_async_dsm"]), (0, 0), rep)
                self.assertGreater(rep["wgmma"], 0, rep)
                if spec["kind"] == "pw":
                    self.assertEqual(
                        rep["setmax"],
                        ["setmaxnreg.dec.sync.aligned.u32 40;", "setmaxnreg.inc.sync.aligned.u32 232;"],
                        rep,
                    )
                    if spec["has_d"]:
                        self.assertEqual(rep["ab_stage"], 3, rep)
                else:
                    self.assertEqual(rep["ld_v8"], 0, rep)
                    self.assertEqual(
                        rep["setmax"],
                        ["setmaxnreg.dec.sync.aligned.u32 104;", "setmaxnreg.inc.sync.aligned.u32 200;"],
                        rep,
                    )


if __name__ == "__main__":
    unittest.main()
