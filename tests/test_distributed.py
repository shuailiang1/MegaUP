"""Run the distributed correctness runner under torchrun.

Each case needs UP supported GPUs on one node; cases with too few GPUs are
skipped. Select with ``pytest -m gpu``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.gpu

REPO = Path(__file__).resolve().parents[1]

# (heads, UP, bias) of square projections at head_dim 128.
CASES = (
    (2, 2, True),  # hidden 256: 128-column shards (two peers per N tile, n_tiles=1)
    (16, 8, False),  # hidden 2048: 256-column shards, one peer per N tile
    (40, 8, True),  # hidden 5120: 640-column shards straddle N tiles
    (10, 2, True),  # hidden 1280: 640-column shards straddle N tiles at UP=2
    (32, 4, False),  # hidden 4096: bulk pull
    (18, 2, True),  # hidden 2304: odd number of 256-column N tiles
    (64, 2, False),  # hidden 8192: 4096-column shards (SM90 col_chunks=1 boundary)
    (66, 2, True),  # hidden 8448: 4224-column shards (SM90 odd 3 col chunks, 64-bit)
)

# Large-M multi-wave shapes (M in {4095, 4096}): >66-cluster STATIC/CLC
# persistence, serpentine swizzle, and CTA 1 tail across BSHD/SBHD/THD.
LARGE_M_SHAPE_ARGS = "--case 1,4096 --sbhd-case 1365,3 --thd-case 1365,1365,1365"

# (runner shape arguments, UP, bias) of rectangular, non-128 head_dim, and large-M
# projections. Peer-write weight is [peer_out_heads*D, heads*D]; pull weight is
# [pull_out_heads*D, pull_in_heads*D]; D is 128 unless given.
RECTANGULAR_CASES = (
    # peer-write: fused GQA QKV [6144, 4096]; pull: [4096, 4096]
    ("--heads 32 --peer-out-heads 48 --pull-in-heads 32", 8, True),
    # peer-write: K/V [1024, 2048]; pull: [2048, 1024]
    ("--heads 16 --peer-out-heads 8", 2, True),
    # peer-write: [8192, 2048]; pull: [2048, 8192]
    (
        "--heads 16 --peer-out-heads 64 --pull-in-heads 64 --pull-out-heads 16",
        4,
        False,
    ),
    # peer-write: [2560, 1040], K not a multiple of 64; pull: [1280, 2560]
    (
        "--head-dim 80 --heads 13 --peer-out-heads 32 --pull-in-heads 32 "
        "--pull-out-heads 16",
        2,
        False,
    ),
    # peer-write and pull: packed QKV [6144, 2048]; the exchanged widths 6144
    # and 2048 each get their own runtime on the process group
    (
        "--heads 16 --peer-out-heads 48 --pull-in-heads 16 --pull-out-heads 48 "
        "--runtime-per-width",
        4,
        True,
    ),
    # head_dim=256 + wide shard_k=8192 (SM90 2 col chunks of 4096, 128-bit, batch=1)
    (
        "--head-dim 256 --heads 16 --peer-out-heads 64 --pull-in-heads 64 "
        "--pull-out-heads 16",
        2,
        True,
    ),
    # single-K-tile PeerWrite K=56 < 64 (k_tile_cnt=1 + TMA zero-pad): [1792, 56]
    (
        "--head-dim 56 --heads 1 --peer-out-heads 32 --pull-in-heads 32 "
        "--pull-out-heads 32",
        2,
        True,
    ),
    # head_dim=64 + 128-column shards (two peers per N tile) at UP=8
    ("--head-dim 64 --heads 16", 8, True),
    # Large-M multi-wave: odd n_tiles=9 (Pull cluster=(1,1,1)) & UP=4 even n_tiles=10
    # (unaligned shard=640, Pull cluster=(1,2,1))
    (f"--heads 18 {LARGE_M_SHAPE_ARGS}", 2, True),
    (f"--heads 20 {LARGE_M_SHAPE_ARGS}", 4, False),
)


def _supported_device_count() -> int:
    if not torch.cuda.is_available():
        return 0
    if torch.cuda.get_device_capability(0)[0] not in (9, 10, 11):
        return 0
    return torch.cuda.device_count()


def _torchrun(up: int, script: str, arguments: list[str], marker: str) -> None:
    if _supported_device_count() < up:
        pytest.skip(f"needs {up} supported GPUs")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={up}",
        script,
        "--up",
        str(up),
        *arguments,
    ]
    completed = subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, timeout=1800
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output[-6000:]
    assert marker in completed.stdout, output[-6000:]


def _run(up: int, bias: bool, shape_args: str) -> None:
    _torchrun(
        up,
        "tests/run_distributed_correctness.py",
        [*shape_args.split(), *(["--bias"] if bias else [])],
        "[CORRECTNESS_RESULT]",
    )


@pytest.mark.parametrize(("heads", "up", "bias"), CASES)
def test_distributed_correctness(heads: int, up: int, bias: bool) -> None:
    _run(up, bias, f"--heads {heads} --head-dim 128")


@pytest.mark.parametrize(("shape_args", "up", "bias"), RECTANGULAR_CASES)
def test_rectangular_distributed_correctness(
    shape_args: str, up: int, bias: bool
) -> None:
    _run(up, bias, shape_args)


@pytest.mark.parametrize(("up", "bias"), ((2, False), (4, True), (8, True)))
def test_back_to_back(up: int, bias: bool) -> None:
    _torchrun(
        up,
        "tests/run_back_to_back.py",
        ["--bias"] if bias else [],
        "[BACK_TO_BACK_RESULT]",
    )


def test_peer_write_dense_d_and_batched_l() -> None:
    """Direct PeerWrite kernel check for dense D (ab_stage=3) and batched L>1 multi-wave."""
    # Keep last so parent pytest does not initialize CUDA before torchrun subprocesses.
    if _supported_device_count() < 1:
        pytest.skip("needs 1 supported GPU")
    from mega_up.kernels.peer_write_gemm import make_peer_write_launch

    device = torch.device("cuda", 0)
    # L=3, M=1473 (CTA 1 partial tail), odd n_tiles=5 (shard_N=640), 90 > 66 clusters.
    batch_l, m, k, n, up = 3, 1473, 512, 1280, 2
    torch.manual_seed(42)
    a = (torch.randn(batch_l, m, k, device=device) * 0.5).to(torch.bfloat16)
    b = (torch.randn(batch_l, n, k, device=device) / (k**0.5)).to(torch.bfloat16)
    bias = torch.randn(n, device=device).to(torch.bfloat16)
    dense_d = torch.full(
        (batch_l, m, n), float("nan"), dtype=torch.bfloat16, device=device
    )
    peers = tuple(
        torch.full(
            (batch_l, m, n // up), float("nan"), dtype=torch.bfloat16, device=device
        )
        for _ in range(up)
    )
    expected = (
        torch.bmm(a.float(), b.float().transpose(1, 2)) + bias.float().view(1, 1, n)
    ).to(torch.bfloat16)
    launch = make_peer_write_launch(
        b, dense_d, peers, a_shape=tuple(a.shape), bias=bias, local_rank=up - 1
    )
    launch(a)
    torch.cuda.synchronize()
    gathered = torch.cat(peers, dim=-1)
    torch.testing.assert_close(gathered, expected, rtol=3e-2, atol=3e-2)
    assert torch.equal(dense_d, gathered)
