# Copyright (c) 2025-2026, QuACK team.
# Copyright (c) 2026 The Mega-UP Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Derived from QuACK's Hopper GemmSm90 persistent kernel and aligned with
# Mega-UP's GemmBase/GemmTmaBase epilogue & mainloop extension contracts so
# PeerWriteMixin and HeadShardPullMixin compose identically across SM100/SM90.

"""Hopper (SM90) 3-WG Cooperative 128x256x64 persistent BF16 GEMM base."""

from dataclasses import replace
from functools import partial
from typing import Optional, Tuple, Type, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_helpers
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum

from .peer_write_gemm import (
    PEER_EPI_TILE_N,
    BatchManager,
    GemmTmaBase,
    NamedBarrierGemm,
    PeerWriteMixin,
    PersistenceMode,
    TileScheduler,
    TileSchedulerArguments,
    TileSchedulerOptions,
    tma_get_copy_fn,
)


@cute.jit
def _convert_layout_acc_frgA(acc_layout: cute.Layout) -> cute.Layout:
    """Convert SM90 WGMMA accumulator ((2, 2, N/8), MMA_M, MMA_N) to ((2, 2, 2), MMA_M, (N/16, MMA_N))."""
    div = 2 if const_expr(acc_layout.shape[0][2] % 2 == 0) else 1
    l_div = cute.logical_divide(acc_layout, ((None, None, div), None, None))
    return cute.make_layout(
        (
            (l_div.shape[0][0], l_div.shape[0][1], l_div.shape[0][2][0]),
            l_div.shape[1],
            (l_div.shape[0][2][1], l_div.shape[2]),
        ),
        stride=(
            (l_div.stride[0][0], l_div.stride[0][1], l_div.stride[0][2][0]),
            l_div.stride[1],
            (l_div.stride[0][2][1], l_div.stride[2]),
        ),
    )


@cute.jit
def _wgmma_step(
    tiled_mma: cute.TiledMma,
    acc: cute.Tensor,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    stage_idx: Int32,
    zero_init: cutlass.Constexpr[bool],
) -> None:
    """Issue one K-tile of SM90 SS WGMMA instructions and commit the group."""
    warpgroup.fence()
    mma_atom = cute.make_mma_atom(tiled_mma.op)
    mma_atom.set(warpgroup.Field.ACCUMULATE, not zero_init)
    rA = tCrA[None, None, None, stage_idx]
    rB = tCrB[None, None, None, stage_idx]
    for k_blk in cutlass.range_constexpr(cute.size(rA.shape[2])):
        cute.gemm(mma_atom, acc, rA[None, None, k_blk], rB[None, None, k_blk], acc)
        mma_atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


class StaticTileScheduler(TileScheduler):
    """Lock-free SM90 STATIC persistent scheduler reusing TileScheduler's swizzle & rotation.

    Because every CTA and warp in a cluster sees the exact same deterministic
    ``work_idx = cluster_idx.z + step * grid_dim.z``, no scheduler pipeline,
    shared-memory handoff, or cross-CTA DSM write is needed.
    """

    def __init__(
        self,
        current_work_idx: Int32,
        num_tiles_executed: Int32,
        params: TileScheduler.Params,
        *,
        loc=None,
        ip=None,
    ):
        self._current_work_idx = current_work_idx
        self.num_tiles_executed = num_tiles_executed
        self.params = params
        self._loc = loc
        self._ip = ip

    @staticmethod
    @cute.jit
    def create(
        params: TileScheduler.Params,
        *,
        loc=None,
        ip=None,
    ) -> "StaticTileScheduler":
        cluster_idx = (
            cute.arch.block_idx()
            if const_expr(cute.size(params.cluster_shape_mnk, loc=loc, ip=ip) == 1)
            else cute.arch.cluster_idx()
        )
        return StaticTileScheduler(
            Int32(cluster_idx[2]), Int32(0), params, loc=loc, ip=ip
        )

    @staticmethod
    def get_grid_shape(
        params: TileScheduler.Params,
        max_active_clusters: Int32,
        *,
        loc=None,
        ip=None,
    ) -> Tuple[Int32, Int32, Int32]:
        num_persistent_clusters = cutlass.min(
            cute.size(params.problem_shape_ncluster_mnl, loc=loc, ip=ip),
            max_active_clusters,
        )
        return (
            params.cluster_shape_mnk[0],
            params.cluster_shape_mnk[1],
            params.cluster_shape_mnk[2] * num_persistent_clusters,
        )

    @cute.jit
    def _delinearize_work_idx(
        self,
        work_idx: Int32,
        *,
        loc=None,
        ip=None,
    ) -> cutlass.utils.WorkTileInfo:
        params = self.params
        is_valid = work_idx < cute.size(params.problem_shape_ncluster_mnl)
        batch_idx, cluster_id_in_problem = Int32(0), Int32(0)
        if is_valid:
            batch_idx, cluster_id_in_problem = divmod(
                work_idx, params.num_clusters_per_problem_fdd
            )
        return TileScheduler._delinearize_work_idx(
            self,
            cluster_id_in_problem,
            bidz=batch_idx,
            is_valid=is_valid,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> cutlass.utils.WorkTileInfo:
        return self._delinearize_work_idx(self._current_work_idx, loc=loc, ip=ip)

    @cute.jit
    def advance_to_next_work(self, *, loc=None, ip=None) -> None:
        self.num_tiles_executed += Int32(1)
        self._current_work_idx = self._current_work_idx + Int32(
            cute.arch.grid_dim()[2] // self.params.cluster_shape_mnk[2]
        )

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in (self._current_work_idx, self.num_tiles_executed, self.params):
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(
            (self._current_work_idx, self.num_tiles_executed, self.params),
            self._values_pos,
        ):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return self.__class__(*tuple(obj_list), loc=self._loc)


class PersistentGemmSm90(GemmTmaBase):
    """3-WG Cooperative 128x256x64 (384T) persistent Hopper BF16 GEMM base.

    Warp assignment (12 warps / 3 warpgroups):
      - W0..W7 (WG0 + WG1, 256T): 2-WG Cooperative WGMMA + Epilogue (W0 issues TMA S2G)
      - W8     (WG2 warp 0):      TMA G2S A/B load
      - W9..11 (WG2 warps 1..3):  Exit immediately for PeerWrite (232/40 regs);
                                  all 3 run ``mainloop_warp`` for Pull (200/104 regs).
    """

    arch = 90
    make_smem_layout_epi = staticmethod(sm90_helpers.make_smem_layout_epi)

    # Dynamic register quotas for 384T @ min_blocks_per_mp=1:
    # ptxas caps launch regs at floor(65536 / 384 / 8) * 8 = 168, so the
    # CTA's actual register pool is 384 * 168 = 64,512 (not 65,536).
    # Exceeding 64,512 deadlocks setmaxnreg.inc waiting for unreleased regs.
    num_regs_mma_peer_write: int = 232
    num_regs_load_peer_write: int = 40
    num_regs_mma_pull: int = 200
    num_regs_load_pull: int = 104

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        a_dtype: Type[cutlass.Numeric],
        mma_tiler_mnk: Union[Tuple[int, int], Tuple[int, int, int]],
        cluster_shape_mnk: Tuple[int, int, int],
        use_clc_persistence: bool = False,
        use_pdl: bool = True,
    ):
        assert acc_dtype is Float32
        assert a_dtype is BFloat16
        assert not use_clc_persistence
        assert len(mma_tiler_mnk) in (2, 3)
        assert cluster_shape_mnk[2] == 1
        self.acc_dtype = acc_dtype
        self.cluster_shape_mnk = cluster_shape_mnk
        self.cta_tile_shape_mnk = (
            tuple(mma_tiler_mnk) if len(mma_tiler_mnk) == 3 else (*mma_tiler_mnk, 0)
        )
        assert self.cta_tile_shape_mnk[0] == 128, (
            f"PersistentGemmSm90 expects single-CTA tile_M=128, got {self.cta_tile_shape_mnk[0]}"
        )
        assert self.cta_tile_shape_mnk[1] == 256, (
            f"PersistentGemmSm90 expects single-CTA tile_N=256, got {self.cta_tile_shape_mnk[1]}"
        )
        self.atom_layout_mnk = (2, 1, 1)
        self.mma_warp_groups = 2
        self.num_threads_per_warp_group = 128
        self.threads_per_cta = (
            self.mma_warp_groups + 1
        ) * self.num_threads_per_warp_group
        self.use_pdl = use_pdl
        self.epi_m_major = True
        self.occupancy = 1
        self.num_epi_warps = self.mma_warp_groups * 4
        self.ab_load_warp_id = self.mma_warp_groups * 4
        self.epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierGemm.Epilogue),
            num_threads=self.num_epi_warps * cute.arch.WARP_SIZE,
        )
        self.num_mcast_ctas_a = self.cluster_shape_mnk[1]
        self.num_mcast_ctas_b = self.cluster_shape_mnk[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.buffer_align_bytes = 1024

        launch_regs = (65536 // (self.occupancy * self.threads_per_cta) // 8) * 8
        reg_pool = self.threads_per_cta * launch_regs
        for mode, regs_mma, regs_load in (
            ("peer_write", self.num_regs_mma_peer_write, self.num_regs_load_peer_write),
            ("pull", self.num_regs_mma_pull, self.num_regs_load_pull),
        ):
            used = (
                self.mma_warp_groups * self.num_threads_per_warp_group * regs_mma
                + self.num_threads_per_warp_group * regs_load
            )
            assert used <= reg_pool, (
                f"setmaxnreg budget overflow ({mode}): "
                f"256*{regs_mma} + 128*{regs_load} = {used} > {reg_pool}"
            )

    def _make_smem_store_op(self, layout, dtype, tiled_copy_t2r):
        del tiled_copy_t2r
        return sm90_helpers.get_smem_store_op(
            layout, elem_ty_d=dtype, elem_ty_acc=self.acc_dtype
        )

    def epi_smem_warp_shape_mnk(self):
        return (self.atom_layout_mnk[0] * 4, self.atom_layout_mnk[1], 1)

    def get_scheduler_arguments(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mD: Optional[cute.Tensor],
        scheduler_args: TileSchedulerOptions,
    ) -> TileSchedulerArguments:
        return replace(
            super().get_scheduler_arguments(mA, mB, mD, scheduler_args),
            persistence_mode=PersistenceMode.STATIC,
        )

    # Mainloop extension points (identical signature to SM100 PersistentGemm).
    def mainloop_to_underlying_arguments(self, args):
        return args

    def mainloop_smem_bytes(self) -> int:
        return 0

    def mainloop_get_smem_struct(self, params):
        return cute.struct.MemRange[Int32, 0]

    def mainloop_get_smem_tensors(self, params, storage):
        return None

    def _setup_attributes(
        self, epilogue_args: GemmTmaBase.EpilogueArguments, *, has_mainloop: bool
    ) -> None:
        self.epi_m_major = self.resolve_epi_m_major(epilogue_args)
        self.tiled_mma = sm90_helpers.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            atom_layout_mnk=self.atom_layout_mnk,
            tiler_mn=(64, self.cta_tile_shape_mnk[1]),
            a_source=warpgroup.OperandSource.SMEM,
        )
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        tile_k = (
            self.cta_tile_shape_mnk[2]
            if self.cta_tile_shape_mnk[2] > 0
            else mma_inst_shape_k * 4
        )
        assert tile_k > 0 and tile_k % mma_inst_shape_k == 0
        self.cta_tile_shape_mnk = (
            self.cta_tile_shape_mnk[0],
            self.cta_tile_shape_mnk[1],
            tile_k,
        )
        # Rank-4 (1, cm, cn, 1) required by create_tma_multicast_mask & PipelineTmaAsync.
        self.cluster_layout_vmnk = cute.make_layout((1, *self.cluster_shape_mnk))

        # Pure (int, int) tuple: PeerWrite uses 64-col (128B NVLink line),
        # Pull uses 32-col local TMA store for compact epilogue SMEM.
        epi_tile_n = 32 if has_mainloop else PEER_EPI_TILE_N
        assert self.cta_tile_shape_mnk[1] % epi_tile_n == 0
        self.epi_tile = (self.cta_tile_shape_mnk[0], epi_tile_n)
        self.epi_tile_shape = (
            self.cta_tile_shape_mnk[0] // self.epi_tile[0],
            self.cta_tile_shape_mnk[1] // self.epi_tile[1],
        )

        if has_mainloop:
            self.num_regs_mma = self.num_regs_mma_pull
            self.num_regs_load = self.num_regs_load_pull
        else:
            self.num_regs_mma = self.num_regs_mma_peer_write
            self.num_regs_load = self.num_regs_load_peer_write

        self.ab_stage, self.epi_stage = self._compute_stages(
            self.cta_tile_shape_mnk,
            self.epi_tile,
            self.a_dtype,
            self.b_dtype,
            self.d_dtype,
            epilogue_args,
            cutlass.utils.get_smem_capacity_in_bytes(f"sm_{self.arch}")
            - self.mainloop_smem_bytes(),
            self.occupancy,
            self.epi_smem_warp_shape_mnk(),
        )

        self.a_smem_layout_staged = sm90_helpers.make_smem_layout_a(
            self.a_layout, self.cta_tile_shape_mnk, self.a_dtype, self.ab_stage
        )
        self.b_smem_layout_staged = sm90_helpers.make_smem_layout_b(
            self.b_layout, self.cta_tile_shape_mnk, self.b_dtype, self.ab_stage
        )
        self.epi_smem_layout_staged = None
        if const_expr(self.d_dtype is not None):
            self.epi_smem_layout_staged = self.make_smem_layout_epi(
                self.d_dtype,
                self.d_layout,
                self.epi_tile,
                self.epi_stage,
            )

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor: cute.Tensor,
        smem_layout: cute.ComposedLayout,
        smem_tile: Tuple[int, int],
        mcast_dim: int,
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        op = (
            cpasync.CopyBulkTensorTileG2SOp()
            if mcast_dim == 1
            else cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        return cpasync.make_tiled_tma_atom(
            op,
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=mcast_dim,
        )

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mD: Optional[cute.Tensor],
        epilogue_args: tuple,
        mainloop_args,
        scheduler_args: TileSchedulerOptions,
        stream: cuda.CUstream,
    ):
        self.a_dtype = mA.element_type
        self.b_dtype = mB.element_type
        self.d_dtype = mD.element_type if mD is not None else None
        assert self.a_dtype is BFloat16
        assert self.b_dtype is BFloat16
        if const_expr(self.d_dtype is not None):
            assert self.d_dtype is BFloat16
        self.a_layout = LayoutEnum.from_tensor(mA)
        self.b_layout = LayoutEnum.from_tensor(mB)
        self.d_layout = LayoutEnum.from_tensor(mD) if mD is not None else None
        self.a_major_mode = self.a_layout.sm90_mma_major_mode()
        self.b_major_mode = self.b_layout.sm90_mma_major_mode()
        self._setup_attributes(
            epilogue_args, has_mainloop=const_expr(mainloop_args is not None)
        )

        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, 0))
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            mA,
            a_smem_layout,
            (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[2]),
            self.num_mcast_ctas_a,
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            mB,
            b_smem_layout,
            (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
            self.num_mcast_ctas_b,
        )
        self.num_tma_load_bytes = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.b_dtype, b_smem_layout)

        tma_atom_d, tma_tensor_d = self.make_tma_epilogue_atoms_and_tensors(mD)
        epilogue_params = self.epi_to_underlying_arguments(epilogue_args)
        mainloop_params = (
            None
            if const_expr(mainloop_args is None)
            else self.mainloop_to_underlying_arguments(mainloop_args)
        )
        tile_sched_params = StaticTileScheduler.to_underlying_arguments(
            self.get_scheduler_arguments(mA, mB, mD, scheduler_args)
        )
        grid = StaticTileScheduler.get_grid_shape(
            tile_sched_params, scheduler_args.max_active_clusters
        )

        epi_smem_size = (
            cute.cosize(self.epi_smem_layout_staged) if mD is not None else 0
        )

        @cute.struct
        class SharedStorage:
            ab_pipeline_array_ptr: cute.struct.MemRange[Int64, self.ab_stage * 2]
            sD: cute.struct.Align[
                cute.struct.MemRange[
                    self.d_dtype if self.d_dtype is not None else Int32,
                    epi_smem_size,
                ],
                self.buffer_align_bytes,
            ]
            epi: self.epi_get_smem_struct(epilogue_params)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype,
                    cute.cosize(self.a_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype,
                    cute.cosize(self.b_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            mainloop: self.mainloop_get_smem_struct(mainloop_params)

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_d,
            tma_tensor_d,
            epilogue_params,
            mainloop_params,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_smem_layout_staged,
            self.epi_tile,
            tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_d: Optional[cute.CopyAtom],
        mD_mnl: Optional[cute.Tensor],
        epilogue_params,
        mainloop_params,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        epi_smem_layout: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        tile_sched_params: TileScheduler.Params,
    ):
        has_D = const_expr(mD_mnl is not None)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.ab_load_warp_id:
            for tma_atom in (tma_atom_a, tma_atom_b, tma_atom_d):
                if const_expr(tma_atom is not None):
                    cpasync.prefetch_descriptor(tma_atom)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ab_pipeline = self.make_ab_pipeline(
            tiled_mma,
            cluster_layout_vmnk,
            storage.ab_pipeline_array_ptr.data_ptr(),
        )
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        sD = (
            storage.sD.get_tensor(epi_smem_layout.outer, swizzle=epi_smem_layout.inner)
            if const_expr(has_D)
            else None
        )
        epi_smem_tensors = self.epi_get_smem_tensors(epilogue_params, storage)
        mainloop_smem = None
        if const_expr(mainloop_params is not None):
            mainloop_smem = self.mainloop_get_smem_tensors(mainloop_params, storage)
        batch_manager = BatchManager.create(
            Int32(cute.size(mA_mkl, mode=[0])),
            Int32(cute.size(mA_mkl, mode=[1])),
        )
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # Producer warpgroup (WG2: W8 TMA load, W9..11 Pull or exit).
        if warp_idx >= self.ab_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            if warp_idx == self.ab_load_warp_id:
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                cta_rank_in_cluster = cute.arch.make_warp_uniform(
                    cute.arch.block_idx_in_cluster()
                )
                block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
                    cta_rank_in_cluster
                )
                a_mcast_mask = (
                    cpasync.create_tma_multicast_mask(
                        cluster_layout_vmnk,
                        block_in_cluster_coord_vmnk,
                        mcast_mode=2,
                    )
                    if const_expr(self.is_a_mcast)
                    else Int32(0)
                )
                b_mcast_mask = (
                    cpasync.create_tma_multicast_mask(
                        cluster_layout_vmnk,
                        block_in_cluster_coord_vmnk,
                        mcast_mode=1,
                    )
                    if const_expr(self.is_b_mcast)
                    else Int32(0)
                )
                a_cta_layout = cute.make_layout(
                    cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                )
                b_cta_layout = cute.make_layout(
                    cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
                )
                tile_scheduler = StaticTileScheduler.create(tile_sched_params)
                work_tile = tile_scheduler.initial_work_tile_info()
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                while work_tile.is_valid_tile:
                    tile_coord_mnkl = work_tile.tile_idx
                    if const_expr(mainloop_params is not None):
                        self.mainloop_wait_a(mainloop_params, tile_coord_mnkl)
                    batch_idx = tile_coord_mnkl[3]
                    gA_mk = cute.local_tile(
                        batch_manager.offset_batch_A(mA_mkl, batch_idx),
                        cute.select(self.cta_tile_shape_mnk, [0, 2]),
                        (tile_coord_mnkl[0], None),
                    )
                    copy_A, _, _ = tma_get_copy_fn(
                        tma_atom_a,
                        cta_coord=block_in_cluster_coord_vmnk[2],
                        cta_layout=a_cta_layout,
                        src_tensor=gA_mk,
                        dst_tensor=sA,
                        mcast_mask=a_mcast_mask,
                    )
                    gB_nk = cute.local_tile(
                        batch_manager.offset_batch_B(mB_nkl, batch_idx),
                        cute.select(self.cta_tile_shape_mnk, [1, 2]),
                        (tile_coord_mnkl[1], None),
                    )
                    copy_B, _, _ = tma_get_copy_fn(
                        tma_atom_b,
                        cta_coord=block_in_cluster_coord_vmnk[1],
                        cta_layout=b_cta_layout,
                        src_tensor=gB_nk,
                        dst_tensor=sB,
                        mcast_mask=b_mcast_mask,
                    )
                    k_tile_cnt = cute.ceil_div(
                        batch_manager.len_k(batch_idx),
                        self.cta_tile_shape_mnk[2],
                    )
                    ab_producer_state = self.load_tma(
                        ab_pipeline,
                        ab_producer_state,
                        (copy_A, copy_B),
                        k_tile_cnt,
                    )
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()
                ab_pipeline.producer_tail(ab_producer_state)
            else:
                if const_expr(mainloop_params is not None):
                    self.mainloop_warp(mainloop_params, mainloop_smem)

        # Consumer warpgroups (WG0 + WG1: W0..W7, 256T Cooperative WGMMA + Epilogue).
        if warp_idx < self.ab_load_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_mma)
            tidx, _, _ = cute.arch.thread_idx()
            is_tma_warp = Boolean(warp_idx == 0)
            warp_group_idx = cute.arch.make_warp_uniform(
                tidx // self.num_threads_per_warp_group
            )
            warp_group_thread_layout = cute.make_layout(
                self.mma_warp_groups,
                stride=self.num_threads_per_warp_group,
            )
            thr_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx))
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = thr_mma.make_fragment_A(tCsA)
            tCrB = thr_mma.make_fragment_B(tCsB)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C(self.cta_tile_shape_mnk[:2]),
                self.acc_dtype,
            )

            tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                tiled_mma, self.d_layout, self.d_dtype, sD, tidx
            )
            tRS_rAcc = self.epi_retile_acc(acc, tiled_copy_r2s)
            load_acc_subtile = partial(self.epi_load_acc_subtile, tRS_rAcc)

            ab_read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            epi_store_pipeline = self.make_epi_store_pipeline()
            tile_scheduler = StaticTileScheduler.create(tile_sched_params)
            work_tile = tile_scheduler.initial_work_tile_info()
            while work_tile.is_valid_tile:
                tile_coord_mnkl = work_tile.tile_idx
                batch_idx = tile_coord_mnkl[3]
                k_tile_cnt = cute.ceil_div(
                    batch_manager.len_k(batch_idx), self.cta_tile_shape_mnk[2]
                )
                ab_read_state = self.mma(
                    ab_pipeline,
                    ab_read_state,
                    tiled_mma,
                    tCrA,
                    tCrB,
                    acc,
                    k_tile_cnt,
                )
                copy_D = None
                if const_expr(has_D):
                    copy_D, _, _ = self.epilog_gmem_copy_and_partition(
                        tma_atom_d,
                        batch_manager.offset_batch_epi(mD_mnl, batch_idx),
                        self.cta_tile_shape_mnk[:2],
                        epi_tile,
                        sD,
                        tile_coord_mnkl,
                    )
                self.epilogue(
                    epilogue_params,
                    None,
                    epi_smem_tensors,
                    epi_store_pipeline,
                    epi_tile,
                    load_acc_subtile,
                    tRS_rD,
                    None,  # No TMEM / tiled_copy_t2r on SM90.
                    tiled_copy_r2s,
                    tRS_sD,
                    copy_D,
                    tile_coord_mnkl,
                    batch_manager,
                    self.epilogue_barrier,
                    tile_scheduler,
                    tidx,
                    is_tma_warp,
                )
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            if is_tma_warp:
                epi_store_pipeline.producer_tail()

    @cute.jit
    def mma(
        self,
        ab_pipeline: cutlass.pipeline.PipelineAsync,
        ab_read_state: cutlass.pipeline.PipelineState,
        tiled_mma: cute.TiledMma,
        tCrA: cute.Tensor,
        tCrB: cute.Tensor,
        acc: cute.Tensor,
        k_tile_cnt: Int32,
    ) -> cutlass.pipeline.PipelineState:
        """Pipelined SM90 WGMMA mainloop with k_pipe_mmas=1 and compile-time scale_d."""
        ab_release_state = ab_read_state.clone()
        if 0 < k_tile_cnt:
            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
            ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
            _wgmma_step(tiled_mma, acc, tCrA, tCrB, ab_read_state.index, True)
            ab_read_state.advance()
            peek_ab_full_status = Boolean(True)
            if 1 < k_tile_cnt:
                peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
            for k_tile in cutlass.range(1, k_tile_cnt, unroll=1):
                ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
                _wgmma_step(tiled_mma, acc, tCrA, tCrB, ab_read_state.index, False)
                warpgroup.wait_group(1)
                ab_pipeline.consumer_release(ab_release_state)
                ab_read_state.advance()
                ab_release_state.advance()
                peek_ab_full_status = Boolean(True)
                if k_tile + 1 < k_tile_cnt:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
            warpgroup.wait_group(0)
            ab_pipeline.consumer_release(ab_release_state)
        return ab_read_state

    @cute.jit
    def epi_load_acc_subtile(
        self,
        tRS_rAcc: cute.Tensor,
        tRS_rD: cute.Tensor,
        epi_coord,
    ) -> None:
        cute.autovec_copy(tRS_rAcc[None, None, None, epi_coord], tRS_rD)

    def epi_retile_acc(
        self,
        acc: cute.Tensor,
        tiled_copy_r2s: cute.TiledCopy,
    ) -> cute.Tensor:
        acc_reshaped = cute.make_tensor(acc.iterator, _convert_layout_acc_frgA(acc.layout))
        epi_acc_shape = (
            acc_reshaped.shape[0],
            *cute.ceil_div(acc_reshaped.shape[1:], self.epi_tile_shape),
        )
        acc_divide = cute.flat_divide(acc_reshaped, epi_acc_shape)
        assert cute.size(acc_divide, mode=[3]) == 1
        tRS_rAcc = cute.group_modes(acc_divide[None, None, None, 0, None, None], 3, 5)
        return tiled_copy_r2s.retile(tRS_rAcc)

    def epilog_smem_store_and_partition(
        self,
        tiled_mma: cute.TiledMma,
        d_layout: Optional[LayoutEnum],
        dtype: Optional[Type[cutlass.Numeric]],
        sD: Optional[cute.Tensor],
        tidx: Int32,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, Optional[cute.Tensor]]:
        if d_layout is None:
            d_layout = LayoutEnum.ROW_MAJOR
        if dtype is None:
            dtype = BFloat16
        copy_atom_r2s = self._make_smem_store_op(d_layout, dtype, None)
        tiled_copy_C_atom = cute.make_tiled_copy_C_atom(copy_atom_r2s, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sD) if sD is not None else None
        sD_shape = sD.shape[:2] if sD is not None else self.epi_tile
        tRS_rD_shape = thr_copy_r2s.partition_S(
            cute.make_identity_tensor(sD_shape)
        ).shape
        tRS_rD = cute.make_rmem_tensor(tRS_rD_shape, self.acc_dtype)
        return tiled_copy_r2s, tRS_rD, tRS_sD

    @cute.jit
    def make_ab_pipeline(
        self,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        ab_pipeline_mbar_ptr: cute.Pointer,
    ) -> pipeline.PipelineAsync:
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * (tiled_mma.size // cute.arch.WARP_SIZE)
        consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, consumer_arrive_cnt
        )
        return pipeline.PipelineTmaAsync.create(
            barrier_storage=ab_pipeline_mbar_ptr,
            num_stages=self.ab_stage,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

    @classmethod
    def _compute_stages(
        cls,
        cta_tile_shape_mnk: Tuple[int, int, int],
        epi_tile: Tuple[int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        d_dtype: Optional[Type[cutlass.Numeric]],
        epilogue_args: GemmTmaBase.EpilogueArguments,
        smem_capacity: int,
        occupancy: int,
        warp_shape_mnk: Tuple[int, int, int] | None = None,
    ) -> Tuple[int, int]:
        epi_tiles = (cta_tile_shape_mnk[0] * cta_tile_shape_mnk[1]) // (
            epi_tile[0] * epi_tile[1]
        )
        epi_stage = min(epi_tiles, 2)
        epi_smem_bytes = cls.epi_smem_bytes(
            epilogue_args,
            cta_tile_shape_mnk,
            epi_tile,
            warp_shape_mnk,
        )
        epi_tile_elems = epi_tile[0] * epi_tile[1]
        d_bytes_per_stage = (
            epi_tile_elems * (d_dtype.width // 8) if d_dtype is not None else 0
        )
        epi_bytes_per_stage = d_bytes_per_stage + epi_smem_bytes.d_stage
        epi_bytes = epi_smem_bytes.unstaged + epi_bytes_per_stage * epi_stage

        a_bytes = (
            cta_tile_shape_mnk[0] * cta_tile_shape_mnk[2] * (a_dtype.width // 8)
        )
        b_bytes = (
            cta_tile_shape_mnk[1] * cta_tile_shape_mnk[2] * (b_dtype.width // 8)
        )
        ab_bytes_per_stage = a_bytes + b_bytes
        mbar_helpers_bytes = 1024
        # Reserve 1024B alignment padding between mbar header, epi, and sA/sB.
        align_pad_bytes = 1024
        remaining_bytes = (
            smem_capacity // occupancy
            - mbar_helpers_bytes
            - align_pad_bytes
            - epi_bytes
        )
        ab_stage = remaining_bytes // ab_bytes_per_stage
        assert ab_stage >= 1, (
            f"SM90 SMEM budget ({smem_capacity} B) cannot fit 1 AB stage "
            f"({ab_bytes_per_stage} B) + epi ({epi_bytes} B)"
        )
        leftover = remaining_bytes - ab_bytes_per_stage * ab_stage
        if epi_bytes_per_stage > 0:
            epi_stage = min(
                epi_tiles, epi_stage + leftover // epi_bytes_per_stage
            )
        return ab_stage, epi_stage


class PeerWriteGemmSm90(PeerWriteMixin, PersistentGemmSm90):
    pass
