#!/usr/bin/env python3
# Copyright (c) The Mega-UP Authors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Back-to-back operations without host synchronization.

A seeded sequence of peer-write and pull calls of several shapes runs with
no host synchronization while random ranks are delayed on the GPU, in one
pass also across stream switches. Every output must equal, bit for bit, the
output of the same call run in isolation. Some consecutive calls fit side by
side in the arena (one barrier each) and some do not (an extra barrier).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
import torch.distributed as dist

from mega_up import (
    initialize_runtime,
    prepare_headshard_pull_gemm_bshd,
    prepare_headshard_pull_gemm_sbhd,
    prepare_headshard_pull_gemm_thd,
    prepare_peer_write_gemm_bshd,
    prepare_peer_write_gemm_sbhd,
    prepare_peer_write_gemm_thd,
    prepare_thd_layout,
)

HEAD_DIM = 128
HIDDEN = 1024
MAX_ROWS = 512
# Up to about 0.2 ms at 2 GHz.
MAX_DELAY_CYCLES = 400_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--up", type=int, required=True)
    parser.add_argument("--calls", type=int, default=160)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bias", action="store_true", help="add fused bias to every op")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    up = dist.get_world_size()
    if up != args.up:
        raise SystemExit(f"--up {args.up} does not match the world size {up}")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    runtime = initialize_runtime(
        dist.group.WORLD, hidden=HIDDEN, max_rows=MAX_ROWS, device=device
    )

    def weight(n: int, k: int, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(seed)
        return (torch.randn(n, k, generator=generator, device=device) / k**0.5).to(
            torch.bfloat16
        )

    def maybe_bias(n: int, seed: int) -> torch.Tensor | None:
        if not args.bias:
            return None
        generator = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(n, generator=generator, device=device).to(torch.bfloat16)

    shard_heads = (HIDDEN // HEAD_DIM) // up
    split = prepare_thd_layout((0, 40, 96, 160), runtime)
    # name: (kind, prepared, input shape); the share of the arena is
    # tokens * exchanged width / (MAX_ROWS * HIDDEN).
    ops = {
        # 19%, packed slab
        "peer_thd": (
            "peer",
            prepare_peer_write_gemm_thd(
                weight(1024, 512, 1),
                runtime,
                heads=4,
                head_dim=HEAD_DIM,
                tokens=96,
                bias=maybe_bias(1024, 101),
            ),
            (96, 4, HEAD_DIM),
        ),
        # 31%, split-sample THD PeerWrite (row gathers)
        "peer_split": (
            "peer",
            prepare_peer_write_gemm_thd(
                weight(1024, 768, 6),
                runtime,
                heads=6,
                head_dim=HEAD_DIM,
                layout=split,
                bias=maybe_bias(1024, 106),
            ),
            (160, 6, HEAD_DIM),
        ),
        # 31%, split samples (row gathers)
        "pull_split": (
            "pull",
            prepare_headshard_pull_gemm_thd(
                weight(768, 1024, 2),
                runtime,
                heads=8,
                head_dim=HEAD_DIM,
                layout=split,
                bias=maybe_bias(768, 102),
                workspace_epochs=16,
            ),
            (up * 160, shard_heads, HEAD_DIM),
        ),
        # 62.5%, B = 2 (permuted copies)
        "peer_bshd": (
            "peer",
            prepare_peer_write_gemm_bshd(
                weight(1024, 1024, 3),
                runtime,
                batch=2,
                sequence=160,
                heads=8,
                head_dim=HEAD_DIM,
                bias=maybe_bias(1024, 103),
            ),
            (2, 160, 8, HEAD_DIM),
        ),
        # 62.5%, SBHD sequence-first PeerWrite
        "peer_sbhd": (
            "peer",
            prepare_peer_write_gemm_sbhd(
                weight(1024, 1024, 7),
                runtime,
                sequence=160,
                batch=2,
                heads=8,
                head_dim=HEAD_DIM,
                bias=maybe_bias(1024, 107),
            ),
            (160, 2, 8, HEAD_DIM),
        ),
        # 75%, B = 2
        "pull_bshd": (
            "pull",
            prepare_headshard_pull_gemm_bshd(
                weight(512, 1024, 4),
                runtime,
                batch=2,
                sequence=192,
                heads=8,
                head_dim=HEAD_DIM,
                bias=maybe_bias(512, 104),
                workspace_epochs=16,
            ),
            (2, up * 192, shard_heads, HEAD_DIM),
        ),
        # 75%, SBHD sequence-first Pull
        "pull_sbhd": (
            "pull",
            prepare_headshard_pull_gemm_sbhd(
                weight(512, 1024, 8),
                runtime,
                sequence=192,
                batch=2,
                heads=8,
                head_dim=HEAD_DIM,
                bias=maybe_bias(512, 108),
                workspace_epochs=16,
            ),
            (up * 192, 2, shard_heads, HEAD_DIM),
        ),
        # the whole arena
        "pull_full": (
            "pull",
            prepare_headshard_pull_gemm_thd(
                weight(256, 1024, 5),
                runtime,
                heads=8,
                head_dim=HEAD_DIM,
                tokens=MAX_ROWS,
                bias=maybe_bias(256, 105),
                workspace_epochs=16,
            ),
            (up * MAX_ROWS, shard_heads, HEAD_DIM),
        ),
    }
    names = sorted(ops)
    sequence_rng = random.Random(args.seed)
    sequence = [sequence_rng.choice(names) for _ in range(args.calls)]
    inputs = []
    for index, name in enumerate(sequence):
        generator = torch.Generator(device=device).manual_seed(
            1_000_003 * args.seed + 997 * index + rank
        )
        inputs.append(
            torch.randn(ops[name][2], generator=generator, device=device).to(
                torch.bfloat16
            )
        )

    def call(index: int) -> torch.Tensor:
        kind, prepared, _ = ops[sequence[index]]
        if kind == "peer":
            return prepared(inputs[index], validate_group=False)
        return prepared(inputs[index], validate_group=False).clone()

    expected = []
    for index in range(args.calls):
        torch.cuda.synchronize()
        dist.barrier()
        expected.append(call(index))
    torch.cuda.synchronize()
    dist.barrier()

    barriers = 0
    barrier = runtime.barrier
    delay_rng = random.Random()

    def delayed_barrier() -> None:
        # Delaying this rank after a barrier delays its reads of the
        # operation's range, while the other ranks move on to the next one.
        nonlocal barriers
        barriers += 1
        barrier()
        if delay_rng.random() < 0.3:
            torch.cuda._sleep(delay_rng.randrange(1, MAX_DELAY_CYCLES))

    runtime.barrier = delayed_barrier
    side = torch.cuda.Stream()
    report: dict[str, object] = {
        "up": up,
        "calls": args.calls,
        "bias": args.bias,
        "ops": names,
        "passes": [],
    }
    failed = False
    for pass_index in range(args.passes):
        rng = random.Random(args.seed + 1000 * (pass_index + 1))
        delay_rng.seed(1_000_003 * args.seed + 97 * pass_index + rank)
        switch_streams = pass_index == args.passes - 1
        stream = torch.cuda.current_stream()
        side.wait_stream(stream)
        barriers = 0
        results = []
        for index in range(args.calls):
            if switch_streams and rng.random() < 0.25:
                stream = side if stream is not side else torch.cuda.default_stream()
            with torch.cuda.stream(stream):
                if rng.random() < 0.3:
                    victim = rng.randrange(up)
                    cycles = rng.randrange(1, MAX_DELAY_CYCLES)
                    if rank == victim:
                        torch.cuda._sleep(cycles)
                results.append(call(index))
        torch.cuda.synchronize()
        mismatches = torch.tensor(
            sum(
                not torch.equal(result, reference)
                for result, reference in zip(results, expected)
            ),
            device=device,
        )
        dist.all_reduce(mismatches)
        passed = int(mismatches.item()) == 0 and args.calls <= barriers < 2 * args.calls
        failed |= not passed
        report["passes"].append(
            {
                "stream_switches": switch_streams,
                "mismatched_calls": int(mismatches.item()),
                "barriers": barriers,
                "passed": passed,
            }
        )
        dist.barrier()
    runtime.barrier = barrier
    report["status"] = "failed" if failed else "passed"
    if rank == 0:
        print("[BACK_TO_BACK_RESULT] " + json.dumps(report, sort_keys=True), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
