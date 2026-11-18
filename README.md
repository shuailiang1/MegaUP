# Mega-UP

Mega-UP provides two CuTe DSL kernels that fuse an attention
projection with the data movement of a Ulysses all-to-all:

1. **Peer-write GEMM** (sequence-parallel to head-parallel). It computes
   `x @ W.T (+ b)` and its epilogue stores every head shard of the output
   directly into the symmetric-memory slot of the GPU that owns those heads.
   It replaces `linear + permute + all_to_all`, the exchange in front of
   attention.
2. **Head-shard pull GEMM** (head-parallel to sequence-parallel). Warps that
   the GEMM leaves idle or waiting pull the head shards of each row from the
   peers' symmetric memory and assemble the dense input while the MMA warps
   already consume completed tiles. It replaces `all_to_all + permute +
   linear`, the exchange after attention.

Neither kernel launches a separate collective or permutation, and both produce
the same bits as the PyTorch reference (`torch.nn.functional.linear` +
`all_to_all_single`) unless cuBLAS itself splits K for the reference at very
small M; see [Correctness](#correctness).

The repository contains only the two kernels, their symmetric-memory runtime,
host APIs for the BSHD, SBHD and packed THD layouts, tests and benchmarks. It
does not contain attention kernels, model code or framework integration.

This branch holds the development version 0.4.0.dev0; release 0.3.0 is on
`main`. [Since 0.3.0](#since-030) lists what changed and how it was measured.

| Layout | `*peer_write_gemm_*`: input to output | `*headshard_pull_gemm_*`: input to output | Layout copies |
| --- | --- | --- | --- |
| BSHD | `[B, S, H, D]` to `[B, U*S, N/(U*D), D]` | `[B, U*S, H/U, D]` to `[B, S, N/D, D]` | contiguous for B = 1, strided for B > 1 |
| SBHD | `[S, B, H, D]` to `[U*S, B, N/(U*D), D]` | `[U*S, B, H/U, D]` to `[S, B, N/D, D]` | contiguous |
| THD (packed) | `[T, H, D]` to `[U*T, N/(U*D), D]` | `[U*T, H/U, D]` to `[T, N/D, D]` | contiguous, or one row gather with a `THDLayout` |

The weight `W` is `[N, K]` (the `torch.nn.functional.linear` layout) with
`K = H*D`, and it does not have to be square: grouped-query K and V
projections, fused QKV projections and output projections whose input width
differs from the model width are all supported. `S` and `T` are the rank-local
sequence length and token count; every rank of the group uses the same shape.

## Supported configurations

The ranks exchange the output of a peer-write projection and the input of a
pull projection, so the exchanged width is `N` for a peer-write and `K` for a
pull. That width has to split into equal head shards; the other width stays
on each rank and only has to fit the GEMM tiles:

| Constraint | Why |
| --- | --- |
| `U` in {2, 4, 8}, ranks of one node with peer access | symmetric memory over NVLink |
| exchanged width a multiple of 256 | the peer-write GEMM tiles N with 256-wide tiles |
| head shard `width / U` a multiple of 128 and of `D` | one warp-wide 64-bit pull copy moves 128 columns; each rank receives whole heads |
| pull output width `N` a multiple of 256 and of `D` | the pull GEMM tiles N with 256-wide tiles |
| peer-write input width `K` a multiple of 8 | TMA rows must be 16-byte aligned |
| BF16 activations, weight and bias, FP32 accumulation | |

`mega_up.supports_shape(width, U)` evaluates the rule for an exchanged width
and `mega_up.unsupported_shape_reason(width, U)` explains a rejection; the
`prepare_*` functions check every constraint. The rule contains no list of
validated sizes: with `head_dim = 128` or `256` every exchanged head count
divisible by `U` is supported, and with `head_dim = 64` every count divisible
by `2U`. Examples:

| Model, projection | `W` (`[N, K]`) | exchanged heads x dim | U = 2 | U = 4 | U = 8 |
| --- | ---: | :---: | :---: | :---: | :---: |
| Wan2.1 1.3B, Q/K/V/O | 1536 x 1536 | 12 x 128 | yes | yes | no (12 heads) |
| LTX-Video, Q/K/V/O | 2048 x 2048 | 32 x 64 | yes | yes | yes |
| Flux.1, HunyuanVideo, Q/K/V/O | 3072 x 3072 | 24 x 128 | yes | yes | yes |
| Llama-3 8B, Q and O | 4096 x 4096 | 32 x 128 | yes | yes | yes |
| Llama-3 8B, K or V | 1024 x 4096 | 8 x 128 | yes | yes | yes |
| Llama-3 8B, fused QKV | 6144 x 4096 | 48 x 128 | yes | yes | yes |
| Wan2.1 / Wan2.2 14B, Cosmos-Predict2.5 14B, Q/K/V/O | 5120 x 5120 | 40 x 128 | yes | yes | yes |
| Step-Video-T2V, Q/K/V/O | 6144 x 6144 | 48 x 128 | yes | yes | yes |
| Llama-3 70B, Q and O | 8192 x 8192 | 64 x 128 | yes | yes | yes |
| Llama-3 70B, K or V | 1024 x 8192 | 8 x 128 | yes | yes | yes |

A fused QKV projection is one peer-write. The kernel splits the output
columns into `U` contiguous blocks, and rank `p` receives columns
`[p*N/U, (p+1)*N/U)`, so the rows of the weight (and the bias) must be grouped
by rank:

- Rows packed per head as `[H, 3, D]` (each head's query, key and value rows
  adjacent, the layout of Megatron-style `query_key_value` layers) are
  already grouped: rank `p` receives heads `[p*H/U, (p+1)*H/U)` as
  `[..., 3*H/U, D]`, which views as `[..., H/U, 3, D]`.
- Rows packed as `[3, H, D]` (all query rows, then all key rows, then all
  value rows, as in `torch.nn.MultiheadAttention.in_proj_weight`) need one row
  permutation of the weight and the bias beforehand.
- With grouped-query attention the block of rank `p` holds its `H_q/U` query
  heads and its `H_kv/U` key and value heads, in the order the caller chose;
  the received `[..., (H_q + 2*H_kv)/U, D]` tensor splits accordingly.

Both kernels accept an optional bias, which most diffusion-transformer
attention projections carry. It is added to the FP32 accumulator before the
single rounding to BF16, exactly like `F.linear(x, W, b)`.

Head shards do not have to align with the 256-wide GEMM tiles: at
N = 5120 / U = 8 each rank owns 640 columns, and the peer-write epilogue
routes every 64-column subtile on its own. An odd number of 256-wide N tiles
(for example N = 2304) is also supported.

## Requirements

- A GPU supported by the kernels; `initialize_runtime` checks the device and
  rejects unsupported ones.
- All ranks of a Ulysses group on one node and mutually peer-accessible.
- Python 3.10 or newer.
- PyTorch 2.7 or newer with NCCL and symmetric-memory support. The runtime
  uses private PyTorch symmetric-memory APIs; revalidate it when upgrading
  PyTorch.
- NVIDIA CUTLASS DSL `>=4.4.2,<4.9` with `apache-tvm-ffi`, and CUDA Python
  `>=12.9,<14`. Tested combinations: CUTLASS DSL 4.4.2 with apache-tvm-ffi
  0.1.8, 0.1.9 and 0.1.15, and CUTLASS DSL 4.8.1 (`nvidia-cutlass-dsl[cu13]`
  for CUDA 13) with apache-tvm-ffi 0.1.15. DSL 4.8.1 needs apache-tvm-ffi
  0.1.10 or newer; the DSL releases in between were not run.
- Contiguous BF16 tensors; a bias must be 16-byte aligned.

Compiling a kernel temporarily installs, then restores, a CUTLASS DSL
argument-converter compatibility shim. Do not compile an unrelated CuTe DSL
kernel concurrently in another Python thread during the first call of a new
configuration.

## Install

```bash
pip install -e .
```

The kernels compile on first use, once per static configuration (weight
shape, U, with or without bias). The token count is a runtime value: changing
the sequence length never recompiles.

## Usage

Launch one process per GPU and pass the Ulysses process group explicitly.

```python
import os

import torch
import torch.distributed as dist

from mega_up import (
    initialize_runtime,
    prepare_headshard_pull_gemm_bshd,
    prepare_peer_write_gemm_bshd,
)

dist.init_process_group("nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)

U = dist.get_world_size()
B, S, D = 1, 32768, 128                   # S: local sequence length
H, H_kv = 32, 8                           # query and key/value heads
hidden = H * D                            # model width
runtime = initialize_runtime(dist.group.WORLD, hidden=hidden, max_rows=B * S, device=device)

torch.manual_seed(0)                      # identical parameters on every rank
w_v = torch.randn(H_kv * D, hidden, dtype=torch.bfloat16, device=device) / hidden**0.5
b_v = torch.randn(H_kv * D, dtype=torch.bfloat16, device=device)
w_o = torch.randn(hidden, H * D, dtype=torch.bfloat16, device=device) / hidden**0.5
b_o = torch.randn(hidden, dtype=torch.bfloat16, device=device)

# linear + all-to-all: [B, S, H, D] -> [B, U*S, H_kv/U, D]
v_proj = prepare_peer_write_gemm_bshd(
    w_v, runtime, batch=B, sequence=S, heads=H, head_dim=D, bias=b_v
)
# all-to-all + linear: [B, U*S, H/U, D] -> [B, S, hidden/D, D]
out_proj = prepare_headshard_pull_gemm_bshd(
    w_o, runtime, batch=B, sequence=S, heads=H, head_dim=D, bias=b_o
)

x = torch.randn(B, S, H, D, dtype=torch.bfloat16, device=device)  # [B, S, hidden] as heads
v = v_proj(x)                                                      # [B, U*S, H_kv/U, D]
attn = torch.randn(B, U * S, H // U, D, dtype=torch.bfloat16, device=device)  # attention output
y = out_proj(attn)                                                 # [B, S, hidden/D, D]
```

The peer-write input only has to factor `K` as `heads * head_dim`, and
`head_dim` is the head size of the exchanged output. `hidden` sizes the arena
for the widest exchanged width of the projections that share the runtime (the
peer-write `N` or the pull `K`). Projections of different exchanged widths
can also use a runtime each: a process group holds one runtime per `hidden`;
see [Runtime](#runtime).

`prepare_*` validates the weight, bias and shape on all ranks, compiles the
kernel if this configuration has not been compiled yet, and binds it to the
weight, the bias and the arena slots. A call of the returned executable
checks its input, launches the kernel and the layout copy, and returns. The
peer-write executable returns a new tensor (or fills `out=`); the pull
executable owns its materialized-input and output buffers, so its result is
overwritten by the next call (clone it to keep it). `peer_write_gemm_*` and
`headshard_pull_gemm_*` are one-shot wrappers that prepare on every call.

The APIs are forward-only building blocks and do not register autograd
formulas; the backward of each projection is the other kernel (the data
gradient of a peer-write projection with weight `W` (`[N, K]`) is a pull GEMM
with weight `W.T` (`[K, N]`), and vice versa).

Every call is collective: all ranks of the group must issue the same calls in
the same order. Before any device-side barrier, the APIs exchange the call's
metadata and every rank's local validation error, so an invalid argument on one
rank raises on all ranks instead of leaving the others waiting in a barrier.
The exchange is a host-side `all_gather_object` and synchronizes the host with
the device; pass `validate_group=False` to the calls of a validated
steady-state loop. A runtime may be used from different CUDA streams one
operation at a time.

### Packed THD

Packed (varlen) training concatenates samples along one token axis. With
`x` of shape `[T, H, D]` (the same `T` on every rank), the THD APIs follow the
usual Ulysses contract: rank `r` holds rows `[r*T, (r+1)*T)` of the global
packed stream, the head-parallel result lists the `U` slabs in rank order
(the global packed order, so global `cu_seqlens` apply unchanged), and the
materialization is one contiguous copy.

```python
from mega_up import prepare_headshard_pull_gemm_thd, prepare_peer_write_gemm_thd

v_proj = prepare_peer_write_gemm_thd(w_v, runtime, heads=H, head_dim=D, tokens=T, bias=b_v)
out_proj = prepare_headshard_pull_gemm_thd(w_o, runtime, heads=H, head_dim=D, tokens=T, bias=b_o)
v = v_proj(x)                                                           # [U*T, H_kv/U, D]
y = out_proj(attn)                                                      # [T, hidden/D, D]
```

The token count is a runtime argument of the kernels, so preparing for a new
`T` binds the compiled kernels again but does not recompile them.

For pipelines that instead split every sample evenly across the ranks (so all
ranks share the rank-local `cu_seqlens`), build a `THDLayout` once per step
with `prepare_thd_layout(cu_seqlens, runtime)` and pass `layout=` to both
calls. Every sample of the head-parallel tensor is then contiguous with its
`U` chunks in rank order and boundaries `layout.cu_seqlens_out`
(`U * cu_seqlens`). The regroup is one row gather (`index_select`) driven by two
precomputed permutations and moves the same bytes as the contiguous copy. The
layout's fingerprint takes part in the collective validation, so a rank whose
`cu_seqlens` differ is rejected on every rank.

### Sequence-first SBHD

Frameworks that keep activations sequence-first (`[S, B, H, D]`, Transformer
Engine's `sbhd` format) use the SBHD APIs. Rank `r` holds sequence chunk `r`,
and the head-parallel tensor lists the chunks in rank order along the sequence
dimension. Because rows are sequence-major, the peer-write receive slots
already have the head-parallel layout and the head-parallel input is already
destination-major, so both copies are contiguous for every `B`.

```python
from mega_up import prepare_headshard_pull_gemm_sbhd, prepare_peer_write_gemm_sbhd

v_proj = prepare_peer_write_gemm_sbhd(
    w_v, runtime, sequence=S, batch=B, heads=H, head_dim=D, bias=b_v
)
out_proj = prepare_headshard_pull_gemm_sbhd(
    w_o, runtime, sequence=S, batch=B, heads=H, head_dim=D, bias=b_o
)
v = v_proj(x_sbhd)                                                       # [U*S, B, H_kv/U, D]
y = out_proj(attn_sbhd)                                                  # [S, B, hidden/D, D]
```

### BSHD with B > 1

The kernels see a matrix with `M = B*S` rows. For `B > 1`, the head-parallel
layout `[B, U*S, H/U, D]` interleaves batches and sources, so the
materialization (peer-write) and the staging (pull) are strided copies instead
of contiguous ones. At hidden 5120, U = 8 and 65,536 tokens per rank, `B = 4`
took 22-25% more API time than `B = 1` with the same token count. SBHD and
packed THD avoid it.

## Design

### Peer-write GEMM

The kernel is a persistent GEMM (256x256 tiles on 2-CTA clusters, dynamic tile
scheduling) derived from QuACK's GEMM. Output column block `p`
(`N/U` columns) belongs to rank `p`. The epilogue converts each 128x64
accumulator subtile to BF16 and issues one TMA store into the destination
rank's slot of the symmetric arena:

- Every row of a subtile reaches the peer as one NVLink write, so the subtile
  width sets the write size. With all eight GPUs exchanging, 128-byte rows
  (64-column subtiles) sustained about 1.6x the peer-write bandwidth of
  64-byte rows (32 columns); wider subtiles gained nothing more. At hidden
  2048 / U = 8 the wider subtile took the peer-write kernel
  from 1.6-1.8x to 1.1-1.2x the dense GEMM, and at 3072 / U = 8 from
  1.16-1.23x to 1.01-1.04x.
- When the 256-wide N tile divides the head shard, the whole tile goes to one
  peer. Otherwise (a shard narrower than the tile, or a shard such as 640
  columns that straddles two tiles) each subtile picks its destination from
  its global column, so the GEMM keeps its full-size tiles.
- N tiles map to destination peers, so if every rank visited the N tiles in
  the same order, all ranks would write into the same one or two peers at any
  moment. The tile scheduler therefore starts each rank at its own column
  block (`peer_n_rotation`). Without the rotation the peer-write kernel runs
  at 1.14x the dense GEMM at hidden 5120 / U = 8 (1.28x with 32-column
  subtiles) and within 3% of it at 4096 / U = 8 and 5120 / U = 4; with it,
  at 1.00-1.01x.
- The optional bias is read per subtile, partitioned exactly like the
  accumulator fragment, and added in FP32 before the conversion.

### Head-shard pull GEMM

The pull kernel is the peer-write kernel's GEMM with `out` as its only output,
on the local GPU: the same 256x256 tiles on 2-CTA clusters, tile scheduling
and store epilogue. The dense input is assembled by the warps that this GEMM
leaves idle or waiting:

- A pull ticket is the largest power-of-two number of whole rows that fits
  24 KiB (16 rows at K = 512, 4 at K = 2048, one row above K = 6144), at
  least one row. Tickets are taken in row order from one atomic queue per
  call. A warp copies a ticket's head shards from the peers into the local
  dense input with per-lane vector loads (256-, 128- or 64-bit lanes, the
  widest that tiles the shard), keeps about 384 BF16 elements per lane in
  registers between the loads and the stores, and then adds one to the
  release-ordered ready count of the ticket's 128-row tile. It takes its
  next ticket only then: a ticket reserved while the current one was copied
  waited for its warp although other warps were free, which delayed the last
  rows of a short queue (2-3% of a call at 1,024 and 2,048 tokens per rank).
- A rank copies a ticket peer by peer and starts at its own shard, so the
  ranks do not all read from the same peer at the same moment.
- Three kinds of warps pull. The warp that the peer-write kernel leaves idle
  pulls until the queue is empty. The A/B load warp waits for a tile's ready
  count before it issues the tile's loads, and pulls tickets instead of
  spinning while rows are missing. With at most ten 256-wide N tiles, the
  scheduler warps also pull while they wait for their next hand-off (the
  hand-off slot becoming free in the scheduler CTA, the next tile arriving in
  the other CTA): such narrow outputs are bound by the pull, whereas with more
  N tiles the scheduler warps' pulling delayed the hand-off. Letting the
  epilogue warps pull instead, while they wait for an accumulator, was 2%
  slower in the median over the narrow outputs measured, but up to 10% faster
  for 2048x8192; the choice is not tuned per shape.
- Tiles are visited M-major (every N tile of an M tile before the next M
  tile), so the rows pulled first are consumed first.
- With dynamic tile scheduling, one cluster is launched per tile and a running
  cluster claims tiles whose clusters have not started. The scheduler warp now
  reserves the slot through which it hands a tile to its cluster before it
  claims the tile, not after. Claiming first let a busy cluster take a tile
  that a free SM would have started at once; when the kernel ran right after
  other work, that could add about one tile time (0.05 ms at 2,048 rows and
  K = 12288). The peer-write kernel shares this scheduler.

`MEGA_UP_PULL_IMPL=legacy` (or `implementation="legacy"` of
`compile_headshard_pull_gemm`) selects the previous pull kernel: the kernel
of release 0.3.0 with the three changes at the end of the list below. It is a
persistent GEMM of its own (128x256 tiles) in which each CTA runs four
epilogue warps, one MMA warp, one TMA warp and two pull warps. Pull warps
take tickets of 4, 8 or 16 rows from a global atomic queue, copy the rows'
head shards from every peer into the local dense input, and publish one
release-ordered ready count per M tile; the TMA warp waits for an M tile's
count before loading its A tiles. Two CTAs of a 1x2 cluster share each M tile
and multicast A. In that kernel:

- The copy uses the widest per-lane vector that tiles the shard: 256-, 128- or
  64-bit lanes (shards that are multiples of 512, 256 or 128 columns).
- A ticket loads its rows of a peer shard into registers before storing any
  of them, so the ticket size sets the remote loads in flight per lane. Each
  load waits for a full NVLink round trip: with 8-row tickets, shards of 256
  columns (512 bytes per row and peer) kept too few loads in flight, and the
  hidden 2048 / U = 8 pull GEMM ran at 1.9-2.0x the dense GEMM; 16-row
  tickets brought it to 1.4-1.5x. Wider shards gained nothing from more rows.
- The row group is bounded to fit the pull warps' registers: 16-row tickets
  up to 256-column shards, 8-row tickets up to 1280, 4-row tickets beyond, and
  row groups wider than 4 x 3072 elements are copied in column chunks.
  Without the bound, 4096-column shards compiled with a stack frame and the
  16384/U=4 pull GEMM ran at 1.33x the dense GEMM instead of 1.17x.
- For 4096-element rows (K = 4096) a bulk-copy ring (one warp, three
  full-row SMEM stages, `cp.async.bulk`) replaces the vector copy; it
  measured faster only for that row length.
- With an odd number of 256-wide N tiles, the second CTA of the last cluster
  computes an out-of-bounds tile: TMA zero-fills its loads and drops its
  stores.
- The C staging buffer is acquired before every RF-to-SMEM write, including
  the first subtile of a tile, so the store pipeline's write-after-read
  dependency holds across tile boundaries regardless of warp timing (see
  [Epilogue regression test](#epilogue-regression-test)).
- Changed since release 0.3.0: a ticket visits the peers starting at the
  rank's own shard, as in the new kernel, so the ranks do not all read from
  the same peer at the same moment. In one paired run this took up to 10% off
  a call at U = 8 (8192x10240 at 2,048 tokens per rank), up to 5% at U = 4,
  and nothing measurable at U = 2.
- Changed since release 0.3.0: epilogue subtiles are 32 columns wide instead
  of 16, so a tile takes half as many TMA stores. That pays when the output
  is wide and the input narrow: 4096x256 and 8192x256 at U = 2 and 65,536
  tokens per rank took 13% and 15% less time. Square weights changed by 3%
  at most.
- Changed since release 0.3.0: the kernel is a programmatic dependent launch,
  like the peer-write kernel. Its pull and TMA warps wait for the preceding
  launch before they read what it wrote. A call changed by 3% at most.

### Runtime

`initialize_runtime` collectively allocates one BF16 symmetric arena of
`max_rows * hidden` elements per rank and validates that every rank requested
the same configuration. An operation on `rows` rows of exchanged width `w`
fits when `rows * w <= max_rows * hidden`, so one runtime serves projections
of different widths. A process group can also hold several runtimes, one per
`hidden`, each with its own arena (for example `hidden = 3F` for a fused QKV
projection and `hidden = F` for the output projection); a repeated call with
the `hidden` of an existing runtime returns that runtime and has to repeat
its `max_rows`. Both kernels use densely packed slots (slot `p` at
`p * rows * w/U`): peer writes land source-major, pull inputs are staged
destination-major. Every operation writes its range of the arenas (the
peer-write kernel writes into the peers', a pull stages into its own), crosses
one symmetric barrier and then reads the range (the peer-write copies the
received rows into ordinary CUDA memory, so no returned tensor aliases the
arena; the pull kernel reads the peers'). Consecutive operations take
disjoint ranges at the two ends of the arena whenever both fit side by side,
so the barrier of an operation also shows that every rank has finished
reading the previous operation's range. When they do not fit, for example
when an operation fills the arena, an extra barrier comes first. Sizing the
arena for twice the largest operation therefore keeps every operation at one
barrier.

Operations on a runtime are not reentrant, and an operation issued on another
CUDA stream than the previous one is ordered after everything the previous
operation enqueued.

A prepared call checks its input against the prepared shape and enqueues the
kernel, the barrier(s) and the layout copy. On the benchmark node at U = 8
that costs about 0.04 ms of host time for either kernel, independent of the
token count.

## Correctness

| Test | Command | Covers |
| --- | --- | --- |
| Layout and shape rules (CPU) | `pytest tests/test_layout.py tests/test_shapes.py` | BSHD/SBHD/THD permutations, the shape rule, tile rotation, pull lane/ticket/chunk selection |
| Distributed correctness | `torchrun --standalone --nproc-per-node=U tests/run_distributed_correctness.py --up U --heads H [--peer-out-heads E] [--pull-in-heads P] [--pull-out-heads Q] [--runtime-per-width] [--bias]` | both kernels through the one-shot and the prepared APIs (a prepared executable is called on two different inputs), square or rectangular weights (peer-write `[E*D, H*D]`, pull `[Q*D, P*D]`), one shared runtime or one runtime per exchanged width, BSHD, SBHD and THD (contiguous and split-sample), bias, collective rejection of rank-local errors |
| Back-to-back operations | `torchrun --standalone --nproc-per-node=U tests/run_back_to_back.py --up U` | a seeded sequence of peer-write and pull calls of five shapes (some consecutive pairs share the arena side by side, some do not) without host synchronization, with random GPU delays on ranks after barriers and stream switches; every output must equal the same call run in isolation bit for bit |
| The same, as pytest | `pytest -m gpu tests/test_distributed.py` | a matrix of square and rectangular weights, U and bias, and the back-to-back test at U = 2, 4, 8; cases with too few GPUs are skipped |
| Epilogue under SM contention (1 GPU) | `python tests/run_pull_gemm_contention.py --hidden 5120 [--out-features N] --up 8 --contention [--bias]` | pull-GEMM output bit-stable across calls while other kernels share the SMs |

The distributed runner compares against explicit PyTorch references
(`F.linear` + `all_to_all_single`, and slice-by-slice regroups for THD that do
not share the library's index tensors) and reports, per check, whether the
result is bitwise equal.

Results on 8-GPU nodes of one type (PyTorch 2.13, CUDA 13.2), with CUTLASS DSL
4.4.2 unless stated otherwise:

- hidden 1280, 2048, 2304, 2560, 3072, 3328, 4096, 4864, 5120, 6144 and 8192
  with every supported U, with and without bias (48 runs), each with BSHD
  cases `(B, S)` = (1, 64), (2, 17), (1, 4096), (3, 1365), SBHD cases
  `(S, B)` = (64, 2), (17, 3), (1365, 3) and THD cases with unequal, odd and
  length-1 samples, contiguous and split-sample: the pulled input is always
  bitwise equal, and both GEMM outputs, through the one-shot and the prepared
  APIs, are bitwise equal to the reference except for the 34-row cases at
  hidden 4864-6144 without bias, which differ by one or two BF16 ulp because
  the cuBLAS reference depends on M there (see "Small M" below).
- With bias, every one of these cases is bitwise equal.
- The same cases, with and without bias, at other head layouts: 128-dim heads
  x 8 (U = 8, 128-column shards), x 12 (U = 2 and 4) and x 56 (U = 8);
  256-dim heads x 8 (U = 8), x 12 (U = 4), x 20 (U = 2) and x 24 (U = 8);
  64-dim heads x 16 (U = 8) and x 32 (U = 4 and 8). Every check is bitwise
  equal except, again, the 34-row cases at hidden 5120 and 6144 without bias.
- Rectangular weights (`W` as `[N, K]`), with the BSHD, SBHD and THD cases
  above: peer-write 6144x4096 (fused grouped-query QKV, U = 8, bias),
  8192x3072 with pull 3072x4096 (U = 4), 1024x2048 with pull 2048x1024 (U = 2,
  bias), 5120x2880 with pull 3072x4096 (64-dim heads, U = 8, bias), 2560x1040
  with pull 1280x2560 (80-dim heads, K not a multiple of 64, U = 2),
  15360x5120 (fused QKV, U = 8), 8192x2048 with pull 2048x8192 (U = 4, bias),
  6144x2048 for both kernels (U = 2 and 4) and 2048x6144 for both kernels
  (U = 4 and 8). Every check is bitwise equal except small-M outputs of the
  2048x8192 pull, the 5120x5120 pull without bias and both 2048x6144 kernels
  (see "Small M").
- One runtime per exchanged width on the same process group
  (`--runtime-per-width`): 6144x4096 with pull 4096x4096 (U = 8, bias),
  8192x3072 with pull 3072x4096 (U = 4, bias), 6144x2048 (U = 2 and 4) and
  2048x6144 (U = 4 and 8). Every check is bitwise equal except the small-M
  outputs of the 2048x6144 kernels.
- Small M: the fused kernels accumulate K in one pass for every M, so a row
  of their output does not depend on the number of rows in the call. The
  cuBLAS reference does for large K: its result for a small call differs by
  one or two BF16 ulp from the same rows of its own 4096-row result (seen for
  K from 4864 to 8192 and calls of 17 to 96 rows; the range depends on the
  shape). These are exactly the reference outputs the fused kernels differ
  from, and both kernels reproduce the rows of the 4096-row cuBLAS result bit
  for bit.
- CUTLASS DSL 4.8.1: hidden 1280, 2304 and 8192 at U = 2, 4096 at U = 4 and
  2048 and 5120 at U = 8, and all rectangular configurations above, with a
  shared runtime and with one runtime per width (19 runs). The outcome is the
  same as with 4.4.2 on the same node, check for check, including the small-M
  reference outputs.
- Contention: 200 calls each at hidden 2304/U=2, 4096/U=8, 5120/U=8 and
  8192/U=2, with and without bias, and for the rectangular pulls 3072x4096
  (U = 4, bias), 2048x8192 (U = 4), 4096x1024 (U = 8, bias) and 1280x4096
  (U = 8), while elementwise or mixed elementwise and GEMM kernels run on a
  side stream: zero changed outputs. With CUTLASS DSL 4.8.1: hidden 2048/U=8,
  2304/U=2 and 5120/U=8 and the rectangular pulls 3072x4096 (U = 4),
  2048x8192 (U = 4), 4096x1024 (U = 8), 1280x4096 (U = 8) and 6144x2048
  (U = 4): zero changed outputs.

### Epilogue regression test

An earlier revision of the pull GEMM waited for the previous TMA store to
finish reading the C staging buffer only between subtiles of one tile, not
across a tile boundary. When SMEM-free kernels share the SM, the epilogue
warps lose issue slots, the MMA runs ahead, and the next tile's first subtile
could overwrite the buffer while the previous tile's last store was still
reading it, silently corrupting the last 16 columns of a tile.
`tests/run_pull_gemm_contention.py` reproduces that regime on one GPU (it
emulates a UP group with local buffers) and checks every call bitwise against
the first; with the old revision it reported 4/200 corrupted calls under
elementwise contention and 72/200 under mixed contention at hidden 2048.
`--kernel-file` loads another kernel revision for A/B runs.

## Performance

The tables of this section were measured with release 0.3.0, except those
under [Since 0.3.0](#since-030).

Setup: one 8-GPU node with NVLink and no other workload, CUTLASS DSL 4.4.2
(for 4.8.1 see [CUTLASS DSL 4.8.1](#cutlass-dsl-481)),
`benchmarks/bench_bshd.py` with the packed THD layout and 65,536 tokens per
rank, 10 warmups and 40 measured iterations. Every configuration ran twice,
back to back: with the SM clocks of the used GPUs locked to one frequency
(`nvidia-smi -lgc`) and at the default clocks; the clocks were sampled during
every run. Every sample is the maximum over the ranks of one
CUDA-event interval; the paths are timed in rotating order and the tables show
medians. Before timing, the benchmark checks the fused outputs against the
PyTorch pipeline; every configuration below was bitwise equal.

- **kernel / GEMM**: the fused kernel alone (input already staged, no
  barriers, no output copy) relative to a dense `torch.mm` with the same M, N
  and K. This is the cost of moving the data inside the GEMM.
- **API vs PyTorch**: speedup of a prepared executable (staging or
  materialization copy and symmetric barriers included, `validate_group=False`)
  over the PyTorch pipeline it replaces: `linear` + destination-major permute +
  NCCL `all_to_all_single` + output copy for the peer-write GEMM, and the
  reverse for the pull GEMM.

Each cell shows the run with the SM clock locked, then the run at the default
clocks. In both settings most runs at hidden 4096 and above reached the board
power limit and ran below the locked or the maximum clock; because the paths
alternate within a run, a ratio still compares them at the same clock.

| hidden | U | peer-write kernel / GEMM | pull kernel / GEMM | peer-write API vs PyTorch | pull API vs PyTorch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 8 | 1.09 / 1.20 | 1.40 / 1.48 | 2.51 / 2.19 | 2.09 / 1.83 |
| 2048 | 4 | 1.01 / 1.04 | 1.34 / 1.37 | 2.70 / 2.46 | 2.19 / 1.96 |
| 2048 | 2 | 1.00 / 1.02 | 1.34 / 1.35 | 2.70 / 2.48 | 2.19 / 2.02 |
| 2304 | 2 | 1.03 / 1.06 | 1.42 / 1.39 | 2.56 / 2.36 | 2.01 / 1.89 |
| 2560 | 4 | 1.01 / 1.05 | 1.26 / 1.28 | 2.53 / 2.34 | 2.11 / 2.00 |
| 2560 | 2 | 1.02 / 1.04 | 1.30 / 1.29 | 2.52 / 2.38 | 2.08 / 1.95 |
| 3072 | 8 | 1.01 / 1.04 | 1.23 / 1.25 | 2.35 / 2.28 | 1.98 / 1.93 |
| 3072 | 4 | 1.01 / 1.03 | 1.23 / 1.24 | 2.38 / 2.33 | 2.01 / 1.94 |
| 3072 | 2 | 1.01 / 1.03 | 1.23 / 1.23 | 2.37 / 2.31 | 2.03 / 1.96 |
| 4096 | 8 | 1.00 / 1.01 | 1.16 / 1.16 | 2.12 / 2.13 | 1.86 / 1.88 |
| 4096 | 4 | 1.00 / 1.00 | 1.16 / 1.16 | 2.14 / 2.13 | 1.89 / 1.88 |
| 4096 | 2 | 1.01 / 1.00 | 1.16 / 1.17 | 2.13 / 2.13 | 1.88 / 1.88 |
| 4864 | 2 | 1.01 / 1.00 | 1.25 / 1.25 | 1.84 / 1.85 | 1.51 / 1.51 |
| 5120 | 8 | 0.99 / 1.00 | 1.19 / 1.19 | 1.93 / 1.93 | 1.64 / 1.60 |
| 5120 | 4 | 1.00 / 1.00 | 1.20 / 1.21 | 1.94 / 1.93 | 1.62 / 1.63 |
| 5120 | 2 | 1.00 / 1.00 | 1.21 / 1.20 | 1.83 / 1.81 | 1.52 / 1.55 |
| 6144 | 8 | 0.95 / 0.95 | 1.15 / 1.14 | 1.86 / 1.84 | 1.56 / 1.55 |
| 6144 | 4 | 0.95 / 0.95 | 1.12 / 1.12 | 1.87 / 1.84 | 1.60 / 1.59 |
| 6144 | 2 | 0.94 / 0.95 | 1.15 / 1.14 | 1.72 / 1.73 | 1.48 / 1.48 |
| 8192 | 8 | 1.00 / 1.00 | 1.15 / 1.16 | 1.64 / 1.63 | 1.42 / 1.42 |
| 8192 | 4 | 1.01 / 1.00 | 1.11 / 1.13 | 1.62 / 1.63 | 1.47 / 1.45 |
| 8192 | 2 | 1.01 / 1.01 | 1.12 / 1.13 | 1.54 / 1.54 | 1.38 / 1.37 |

The peer-write kernel costs what the GEMM alone costs (0.94-1.06x; below 1.0
at hidden 6144, where its GEMM is faster than the cuBLAS kernel `torch.mm`
selects) everywhere except at hidden 2048 / U = 8 (1.09-1.20x). The pull
kernel takes 1.11-1.30x the GEMM from hidden 2560 on and 1.34-1.48x at hidden
2048 and 2304. The exchange is hardest to hide at small hidden and large U:
the bytes a rank exchanges grow with `hidden` while the GEMM work grows with
`hidden^2`, and a larger U sends a larger share, `(U-1)/U`, of the output to
peers. At hidden 2048 / U = 8 hiding it completely would take more peer-write
bandwidth than the kernel sustains (see [Peer-write GEMM](#peer-write-gemm)).

Token count, hidden 5120 / U = 8:

| tokens / rank | peer-write kernel / GEMM | pull kernel / GEMM | peer-write API vs PyTorch | pull API vs PyTorch |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 0.99 / 1.04 | 1.38 / 1.50 | 1.61 / 1.58 | 1.18 / 1.09 |
| 16384 | 1.01 / 1.03 | 1.34 / 1.35 | 1.79 / 1.73 | 1.40 / 1.30 |
| 32768 | 1.00 / 1.01 | 1.24 / 1.25 | 1.89 / 1.89 | 1.56 / 1.53 |
| 65536 | 0.99 / 1.00 | 1.19 / 1.19 | 1.93 / 1.93 | 1.64 / 1.60 |
| 131072 | 1.00 / 1.01 | 1.17 / 1.18 | 1.96 / 1.96 | 1.68 / 1.69 |

The pull kernel's overhead grows as M shrinks, and the API speedups fall
because each call's barriers and host-side work do not shrink with M (the
benchmark synchronizes after every sample, so the host work before a call's
first launch is part of the sample, for the PyTorch pipeline as well).

Bias, 65,536 tokens per rank (the PyTorch pipeline adds the bias with
`addmm`):

| hidden | U | peer-write kernel time, bias / no bias | pull kernel time, bias / no bias | peer-write API vs PyTorch | pull API vs PyTorch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3072 | 8 | 1.00 / 1.01 | 1.00 / 1.00 | 2.35 / 2.26 | 2.00 / 1.92 |
| 5120 | 8 | 1.00 / 1.00 | 1.00 / 1.01 | 1.95 / 1.93 | 1.62 / 1.63 |
| 5120 | 4 | 1.00 / 1.00 | 1.00 / 0.99 | 1.95 / 1.92 | 1.62 / 1.61 |
| 5120 | 2 | 1.01 / 1.00 | 1.00 / 0.99 | 1.83 / 1.82 | 1.53 / 1.54 |

The fused bias costs nothing measurable inside either kernel.

### Rectangular weights

The exchanged bytes per GEMM FLOP scale with `1/K` for a peer-write and with
`1/N` for a pull, so a rectangular projection costs about what a square one
with the same `K` (peer-write) or the same `N` (pull) costs. Measured on
another node of the same type at the default clocks, with the square shapes
in the same session for reference (65,536 tokens per rank, packed THD):

| Peer-write `W` | pull `W` | U | peer-write kernel / GEMM | pull kernel / GEMM | peer-write API vs PyTorch | pull API vs PyTorch |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6144x4096 | 4096x4096 | 8 | 0.92 | 1.14 | 2.15 | 1.82 |
| 15360x5120 | 5120x5120 | 8 | 1.00 | 1.18 | 1.96 | 1.58 |
| 12288x3072 | 3072x4096 | 4 | 1.01 | 1.20 | 2.32 | 1.97 |
| 5120x2880 | 3072x4096 | 8 | 1.02 | 1.25 | 2.27 | 1.81 |
| 1024x4096 | 4096x1024 | 8 | 0.99 | 1.32 | 1.62 | 1.23 |
| 8192x2048 | 2048x8192 | 4 | 1.21 | 1.26 | 2.43 | 2.35 |
| 8192x2048 | 2048x8192 | 8 | 1.23 | 1.30 | 2.22 | 2.14 |
| 5120x5120 | 5120x5120 | 8 | 0.99 | 1.18 | 1.90 | 1.60 |
| 4096x4096 | 4096x4096 | 8 | 1.01 | 1.14 | 2.05 | 1.86 |
| 3072x3072 | 3072x3072 | 4 | 1.02 | 1.23 | 2.23 | 1.93 |
| 2048x2048 | 2048x2048 | 8 | 1.15 | 1.43 | 2.07 | 1.71 |
| 2048x2048 | 2048x2048 | 4 | 1.01 | 1.34 | 2.31 | 1.82 |

From `K = 2880` on, the peer-write runs at the GEMM's speed for fused QKV and
narrow K/V projections alike (the 6144x4096 kernel is faster than the cuBLAS
kernel `torch.mm` selects for that shape). At `K = 2048` it is limited by the
peer-write bandwidth, as the square 2048 / U = 8 case is: the 8192x2048
projection writes four times the bytes of the square 2048 projection, while
its GEMM takes only 3.7 times as long. The pulls with `N` from 2048 to 5120
take 1.14-1.30x the GEMM, the 2048x8192 pull less than the square 2048 pull.
A pull with a narrow input (`K = 1024` at U = 8, 128-column shards, for
example the data gradient of a grouped-query K/V projection) adds 0.12 ms,
about what the square 2048 pulls add, to a GEMM of only 0.36 ms; 32-row pull
tickets did not shorten it.

### CUTLASS DSL 4.8.1

The kernels compiled by CUTLASS DSL 4.8.1 take the same GPU time as those
compiled by 4.4.2. On one GPU, with local buffers as peers and eight
back-to-back launches per timing interval, the pull kernel took 0.45 ms with
4.8.1 and 0.46 ms with 4.4.2 at hidden 2048, and 2.66 and 2.69 ms at 5120
(65,536 rows); the peer-write kernels agreed within 0.2%. Both kernels are
launched through TVM-FFI; a pull launch takes about 0.009 ms of host time
with 4.8.1 and 0.007 ms with 4.4.2.

In the 8-GPU benchmark on a third node at the default clocks, the twelve
configurations of the table above and 6144x2048 for both kernels at U = 4
ran with both versions back to back, twice. Over the 26 kernel and shape
combinations, the kernel / GEMM ratio with 4.8.1 was 0.97-1.04x the ratio
with 4.4.2 (median 1.00x). The 4.4.2 ratios on that node were within 0.04 of
the table above; 6144x2048 at U = 4 took 1.19x (peer-write) and 1.16x (pull)
the GEMM.

### Since 0.3.0

This development version changes three things, and they matter most at small
token counts:

- **Per-call cost.** A prepared call costs about 0.04 ms of host time instead
  of 0.11 ms (peer-write) and 0.21 ms (pull), and crosses one symmetric
  barrier instead of two when the arena holds two operations side by side
  (see [Runtime](#runtime)).
- **Pull kernel.** The pull GEMM runs on the peer-write kernel's GEMM core
  (see [Head-shard pull GEMM](#head-shard-pull-gemm)).
- **Previous pull kernel.** The pull kernel of release 0.3.0 stays selectable
  with `MEGA_UP_PULL_IMPL=legacy` and has three changes of its own (the last
  three items of the list in that section).

The numbers below compare the new pull kernel with the pull kernel of release
0.3.0 as it was, before those three changes ("the 0.3.0 kernel"; see further
below for the changed one). Both were compiled in one process, each with a
process group, a runtime and a prepared executable of its own, so both use
this version's per-call path. Six paths were timed in one loop: the PyTorch
pipeline, the dense GEMM and, for each kernel, the prepared call and the
kernel alone. Every sample starts after a host synchronization and is the
maximum over the ranks. The order of the paths is drawn anew for every
iteration, the same on all ranks, because the time of a path depends on the
path before it: at 2,048 tokens per rank and U = 8, a prepared call took
0.03-0.04 ms longer after the PyTorch pipeline than after another prepared
call, so a fixed order favours the paths that never follow the pipeline. For
the same reason the speedups over the PyTorch pipeline in this section hold
for this loop and are not comparable with the tables above. The matrix ran
twice; every number is the geometric mean of the two runs' medians. Between
the runs, the ratio of the two kernels' call times differed by 0.8% in the
median, by 2.9% at the 90th percentile and by at most 8.6%.

One 8-GPU node of the type used above with no other workload, default clocks,
CUTLASS DSL 4.4.2, packed THD, no bias. The 176 configurations are the square
weights from 2048 to 8192 at 1,024 to 150,000 tokens per rank and U = 2, 4
and 8, and seven rectangular pulls (4096x12288, 5120x6144, 8192x10240,
2048x8192, 4096x1024, 4096x4608 and 3072x4096) at 1,024 to 65,536 tokens per
rank, each at one to three of these U. In every configuration the outputs of
the two kernels and of the PyTorch pipeline were bitwise equal.

Token count, U = 8: the pull API's speedup over the PyTorch pipeline with
either kernel, and the time of the call with the new kernel relative to the
call with the 0.3.0 kernel:

| tokens / rank | hidden 5120: 0.3.0 kernel | new kernel | call time, new / 0.3.0 | hidden 4096: 0.3.0 kernel | new kernel | call time, new / 0.3.0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1.29x | 1.40x | 0.92 | 1.60x | 1.63x | 0.98 |
| 2048 | 1.13x | 1.34x | 0.84 | 1.50x | 1.52x | 0.98 |
| 4096 | 1.21x | 1.48x | 0.82 | 1.46x | 1.51x | 0.97 |
| 8192 | 1.37x | 1.62x | 0.85 | 1.62x | 1.67x | 0.97 |
| 16384 | 1.46x | 1.67x | 0.87 | 1.69x | 1.80x | 0.94 |
| 32768 | 1.64x | 1.86x | 0.88 | 1.84x | 1.95x | 0.94 |
| 65536 | 1.68x | 1.87x | 0.90 | 1.95x | 2.09x | 0.93 |
| 150000 | 1.76x | 1.91x | 0.92 | 2.00x | 2.11x | 0.95 |

From 16,384 tokens per rank on, the new kernel alone took 1.00-1.05x the
dense GEMM in these rows and the 0.3.0 kernel 1.05-1.20x.

All configurations, by output width (minimum to maximum, median in
parentheses):

| output width N | U | call time, new / 0.3.0 kernel | kernel alone, new / 0.3.0 | API vs PyTorch, 0.3.0 kernel | API vs PyTorch, new kernel |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3072 and wider | 2, 4, 8 | 0.73-0.99 (0.91) | 0.69-1.03 (0.90) | 0.97-2.17x | 1.27-2.40x |
| below 3072 | 8 | 0.80-0.99 (0.94) | 0.79-1.02 (0.94) | 1.15-2.30x | 1.31-2.42x |
| below 3072 | 4 | 0.93-1.03 (0.97) | 0.95-1.09 (0.98) | 1.21-2.45x | 1.18-2.47x |
| below 3072 | 2 | 0.88-1.03 (0.97) | 0.86-1.14 (0.98) | 1.39-2.21x | 1.45-2.40x |

With outputs of 3072 columns and more, the call with the new kernel was
faster than the call with the 0.3.0 kernel in all 128 configurations. With
narrower outputs it was 2-3% slower in 6 of 48 configurations, all with
U = 2 or 4: four at 1,024 tokens per rank, and 2048x2048 with U = 2 at 2,048
and at 8,192 tokens per rank. Narrow outputs are bound by the pull, and at
1,024 and 2,048 tokens per rank the new kernel alone took up to 1.14x the
time of the 0.3.0 kernel.

Against the PyTorch pipeline, the same loop was also run once outside this
matrix with the new kernel: at 128, 256 and 512 tokens per rank (the square
weights above and nine rectangular pulls, 90 configurations), for pulls with
a narrow input (K = 256, 512 and 1024, outputs of 2048 to 8192 columns, 1,024
to 65,536 tokens per rank, 32 configurations), with a bias (24 configurations)
and for square weights of 1024 to 1536 columns (24 configurations). Over
these and the matrix, 346 configurations in all, the pull API was faster than
the PyTorch pipeline in every measurement, by 1.14x (8192x256, U = 2, 65,536
tokens per rank) to 2.51x; with the 0.3.0 kernel, three configurations
measured 0.94-0.99x. The peer-write API was faster in all 132 configurations
measured in this way (weights from 1024x1024 to 15360x5120, 128 to 65,536
tokens per rank, U = 2, 4 and 8), by 1.23x to 2.72x. The outputs were bitwise
equal to the pipeline's except at 128 tokens per rank for the 4096x12288 pull
and the 1024x4096 peer-write, where they equal the same rows of a 4,096-row
cuBLAS call (see "Small M" under [Correctness](#correctness)).

All these calls cross one barrier, and the smallest margin over the pipeline
in any of these measurements was 0.025 ms. With an arena that one operation
fills, a call crosses two barriers and took 0.006-0.014 ms longer: six pulls
and two peer-writes measured in this way, including those with the smallest
margins, were 1.10-1.31x and 1.11-1.14x faster than the pipeline. The
one-shot wrappers, which prepare on every call, were not measured.

The previous kernel with its three changes was measured in the same loop:
side by side with the 0.3.0 kernel and the new kernel in a build in which
each change was a switch (the matrix three times, the configurations outside
it once), and with this version next to the new kernel (the matrix once). In
the matrix its call took 0.83-1.02x the time of the call with the 0.3.0
kernel (geometric mean of the three runs; median 0.97x at U = 8, 0.99x at
U = 4 and 1.00x at U = 2), and 0.95-1.01x from 32,768 tokens per rank on. It
was faster than the PyTorch pipeline in every measurement of the 346
configurations, by 1.06x (8192x8192, U = 8, 2,048 tokens per rank) to 2.57x,
including the three configurations in which the 0.3.0 kernel was not. The
call with the new kernel took 0.80-1.05x the time of the call with the
changed previous kernel in the matrix (with this version; median 0.94x) and
0.77-1.06x in the configurations outside it (median 0.97x), and was the
faster of the two in 276 of the 346 configurations. The previous kernel was
faster by more than 2% in 35 configurations, 31 of them with U = 2 or 4 and
most of them at up to 1,024 tokens per rank with an output narrower than 3072
columns or an input of at most 512 columns.

The scheduler change is shared with the peer-write kernel. With the two
orders compiled side by side and timed once in such a loop (17
configurations: weights from 2048x2048 to 12288x4096 with K from 1024 to
5120, U = 2, 4 and 8, 2,048 to 65,536 tokens per rank), the peer-write call
took 0.93-1.01x and the kernel alone 0.96-1.04x the time with the 0.3.0
order, and both stayed within 1% at 65,536 tokens per rank.

Against release 0.3.0 as a whole, the peer-write kernel was measured before
that change, with the two versions in separate processes that time the paths
in the same fixed rotation: the fused QKV projection and the data gradient of
the output projection of six attention geometries (hidden 4096 to 8192, 32 or
64 query heads, 2 to 32 key/value heads, D = 128), 128 configurations at
2,048 to 8,192 tokens per rank. The call took 0.74-0.99x the time of the
0.3.0 call (median 0.93x), its speedup over the PyTorch pipeline rose from
1.00-1.47x to 1.21-1.65x at 2,048 tokens and from 1.48-1.85x to 1.53-1.91x at
8,192 tokens, and the kernel alone took 0.99-1.03x; at 65,536 tokens per rank
(15 configurations) the kernel alone took 1.00-1.01x.

Correctness of this version, with the new pull kernel and again with
`MEGA_UP_PULL_IMPL=legacy`: `pytest -m gpu tests/test_distributed.py` passes
with CUTLASS DSL 4.4.2 (the matrix of weights, U and bias, and the
back-to-back test at U = 2, 4 and 8), the back-to-back test also passes with
DSL 4.8.1, and the contention test reports zero changed outputs in thirteen
configurations (hidden 2048 to 5120 and the pulls 3072x4096, 2048x8192,
4096x1024, 1280x4096, 6144x2048 and 8192x256, at U = 2, 4 and 8, with and
without bias, under elementwise and mixed contention). The larger matrix
under [Correctness](#correctness) was run with release 0.3.0 and has not been
repeated.

### End to end

In an end-to-end study with the diffusers implementations of Wan2.2-A14B and
Cosmos-Predict2.5-14B (hidden 5120 = 40 heads x 128, U = 8, 16 equal-length
480p or 8 720p videos packed per step, 65K to 85K rows per GPU, SM clocks
pinned), an earlier revision of these kernels replaced the Q, K and V
projections (peer-write) and the output projection (pull) together with their
Ulysses exchange. One denoising step became 5.9-7.8% faster on Cosmos and
5.2-6.9% faster on Wan2.2, and one training step (forward and backward with
activation checkpointing) 4.2-6.1% and 3.7-5.6% faster. Removing the exchange
altogether would gain 5-10%, so the kernels realized 83-88% (Cosmos) and
69-73% (Wan2.2) of that bound. Cosmos's outputs were bit-identical to the
conventional path. Most of Wan2.2's remaining gap was work outside the
kernels: its projection biases and its QK RMSNorm over all heads were applied
to the head shards separately (about 1% of the step). The bias is now fused;
the cross-head normalization still needs a per-token statistic from every
rank. At the default clocks the steps gained 4.2-6.0% and 3.1-3.7%
(denoising) and 2.5-4.5% and 2.5-3.3% (training): under the power limit the
GPUs throttled by different amounts, and every exchange waited for the
slowest GPU.

## Limitations

- Widths: the exchanged width follows the shape rule above, and the pull
  output width must be a multiple of 256 (a 2880-wide output projection is not
  supported; a 2880-wide peer-write input is).
- A pull with a narrow input and a wide output gains least. At 65,536 tokens
  per rank, 8192x256 at U = 2 was 1.14x faster than the PyTorch pipeline (the
  kernel took 1.09x the GEMM) and 4096x512 at U = 4 1.60x (1.04x the GEMM);
  with the 0.3.0 kernel these calls measured 0.94x and 1.34x.
- BF16 only; no FP8.
- One node: U in {2, 4, 8} over NVLink.
- Forward-only host APIs; no autograd integration.
- A normalization across all heads between the projection and attention (for
  example Wan's QK RMSNorm over the full hidden dimension) needs a per-token
  statistic from every rank and is not fused.

## Source layout

```text
mega_up/
  kernels/
    peer_write_gemm.py       peer-write GEMM (QuACK-derived, Apache-2.0)
    headshard_pull_gemm.py   head-shard pull GEMM on that GEMM, and the
                             previous pull kernel
  ops.py                     BSHD / SBHD / THD host APIs
  runtime.py                 symmetric arena, barriers, shape rule
benchmarks/
  bench_bshd.py
tests/
  test_layout.py
  test_shapes.py
  test_distributed.py
  run_distributed_correctness.py
  run_back_to_back.py
  run_pull_gemm_contention.py
```

## License

Project-authored code is MIT-licensed. `peer_write_gemm.py` retains its
Apache-2.0 QuACK lineage and notices; the pull kernel imports its GEMM and
does not copy it. See `LICENSE`, `NOTICE`, and `THIRD_PARTY_LICENSES.md`.
