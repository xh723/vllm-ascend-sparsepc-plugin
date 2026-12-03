#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend-sparse-pc plugin.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Wire sparse GDN checkpoints into vLLM Ascend 0.23.0."""

from __future__ import annotations

import logging
from collections import Counter
from functools import wraps

from vllm_ascend_sparse_pc import envs
from vllm_ascend_sparse_pc.runtime import (
    CheckpointKey,
    SparseCacheScheduler,
    SparseCacheWorker,
)

# vLLM configures the "vllm" logger and its descendants in the server.
logger = logging.getLogger(f"vllm.{__name__}")
_APPLIED: set[str] = set()


def _preimport_ascend_ops() -> None:
    """Break a latent vllm-ascend circular import before patching.

    ``vllm_ascend.ops.fused_moe.experts_selector`` imports
    ``vllm_ascend.device.device_op`` at module top level, which in turn imports
    ``vllm_ascend.ops.triton.fla`` and therefore re-enters ``vllm_ascend.ops``
    while the package ``__init__`` is still executing::

        ops/__init__            -> import fused_moe
        fused_moe               -> from experts_selector import select_experts
        experts_selector        -> from device_op import DeviceOperator
        device_op               -> from ops.triton.fla.chunk_scaled_dot_kkt import ...
        ops/__init__ (re-entry) -> import fused_moe
        fused_moe               -> from experts_selector import select_experts
                                    ^ experts_selector is still partially
                                      initialized (select_experts undefined)

    This cycle is harmless when ``vllm_ascend.ops`` is imported *first*: the
    triton ``fla`` submodules have no back-edge to ``experts_selector``, so
    ``ops/__init__`` completes and ``select_experts`` is defined before any
    ``vllm_ascend.quantization`` -> ``w4a8_mxfp4`` -> ``experts_selector`` path
    runs. The plugin's entry point fires during vllm's general-plugin load,
    ahead of ``NPUPlatform.pre_register_and_update`` (which imports
    ``vllm_ascend.quantization``), so we eagerly initialise ``ops`` here to
    establish the safe order and avoid leaving a partially-initialised module in
    ``sys.modules``.
    """
    try:
        import vllm_ascend.ops  # noqa: F401
    except (ImportError, AttributeError) as exc:
        # Only reachable outside a vllm runtime (e.g. CPU unit tests). The
        # per-patch import guards below handle that case too.
        logger.debug(
            "vllm-ascend-sparse-pc: could not pre-import vllm_ascend.ops (%s).",
            exc,
        )


def _supported_speculative_tokens(config, block_count: int) -> int | None:
    if config is None:
        return 0 if block_count == 0 else None
    # vLLM 0.23 normalizes qwen3_5_mtp to mtp before building the cache specs.
    if config.method in ("mtp", "qwen3_5_mtp"):
        tokens = config.num_speculative_tokens
        if block_count > 0 and tokens == block_count:
            return tokens
    return None


def _patch_scheduler() -> None:
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
    from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
        AscendHybridKVCacheCoordinator,
    )

    original_init = Scheduler.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        coordinator = self.kv_cache_manager.coordinator
        if not isinstance(coordinator, AscendHybridKVCacheCoordinator):
            logger.info(
                "Sparse prefix cache is inactive (coordinator=%s, "
                "requires AscendHybridKVCacheCoordinator).",
                type(coordinator).__name__,
            )
            return
        attention = []
        mamba = []
        for idx, (spec, group_ids, manager_cls) in enumerate(coordinator.attention_groups):
            if isinstance(spec, FullAttentionSpec):
                drop_tail = idx in coordinator.eagle_attn_group_indices
                attention.append((spec, group_ids, manager_cls, drop_tail))
            elif isinstance(spec, MambaSpec):
                mamba.append((spec, group_ids))
        config = self.vllm_config
        parallel = config.parallel_config
        v2_runner = getattr(self, "use_v2_model_runner", False)
        if not (
            coordinator.enable_caching
            and attention
            and len(mamba) == 1
            and len(coordinator.attention_groups) == len(attention) + len(mamba)
            and mamba[0][0].mamba_cache_mode == "align"
            and mamba[0][0].mamba_type == MambaAttentionBackendEnum.GDN_ATTN
            and config.kv_transfer_config is None
            and getattr(config, "ec_transfer_config", None) is None
            and not v2_runner
            and parallel.pipeline_parallel_size == 1
            and coordinator.pcp_world_size == coordinator.dcp_world_size == 1
            and parallel.distributed_executor_backend in ("uni", "mp", None)
            and getattr(parallel, "nnodes_within_dp", 1) == 1
        ):
            logger.info(
                "Sparse prefix cache is inactive for this engine configuration "
                "(prefix_caching=%s, cache_specs=%s, mamba_modes=%s, v2_runner=%s, "
                "executor=%s, pp=%d, pcp=%d, dcp=%d, nodes=%d, "
                "kv_transfer=%s, encoder_transfer=%s).",
                coordinator.enable_caching,
                [type(spec).__name__ for spec, _, _ in coordinator.attention_groups],
                [(spec.mamba_cache_mode, str(spec.mamba_type)) for spec, _ in mamba],
                v2_runner,
                parallel.distributed_executor_backend,
                parallel.pipeline_parallel_size,
                coordinator.pcp_world_size,
                coordinator.dcp_world_size,
                getattr(parallel, "nnodes_within_dp", 1),
                config.kv_transfer_config is not None,
                getattr(config, "ec_transfer_config", None) is not None,
            )
            return

        speculative_tokens = _supported_speculative_tokens(
            config.speculative_config, mamba[0][0].num_speculative_blocks
        )
        if speculative_tokens is None:
            logger.info(
                "Sparse prefix cache is inactive for this speculative cache configuration "
                "(method=%s, draft_tokens=%s, gdn_state_slots=%d).",
                getattr(config.speculative_config, "method", None),
                getattr(config.speculative_config, "num_speculative_tokens", None),
                mamba[0][0].num_speculative_blocks,
            )
            return
        # A zero budget leaves the engine on its native prefix cache.
        if envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_BUDGET_GB <= 0:
            logger.info("Sparse prefix cache is inactive (nonpositive CPU checkpoint budget).")
            return
        runtime = SparseCacheScheduler(
            coordinator, parallel.tensor_parallel_size, attention,
            speculative_tokens=speculative_tokens,
        )
        install_sparse_cache(self, runtime, mamba[0][1])
        logger.info(
            "Sparse prefix cache enabled (alignment=%d tokens, interval=%d tokens, "
            "CPU budget=%d bytes per worker, speculative_tokens=%d).",
            runtime.alignment, runtime.interval, runtime.budget, runtime.speculative_tokens,
        )

    Scheduler.__init__ = init


def _patch_mamba_manager(manager) -> None:
    """Allocate a private source slot for the native align-mode copy."""
    original_allocate = manager.allocate_new_computed_blocks
    original_count = manager.get_num_blocks_to_allocate

    def allocate(
        request_id, new_computed_blocks, num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        if num_local_computed_tokens and not new_computed_blocks:
            # The native external-state allocation already reserves exactly the
            # last live slot and pads the earlier positions with null blocks.
            return original_allocate(request_id, (), 0, num_local_computed_tokens)
        return original_allocate(
            request_id, new_computed_blocks, num_local_computed_tokens,
            num_external_computed_tokens,
        )

    def count(
        request_id, num_tokens, new_computed_blocks, total_computed_tokens,
        num_tokens_main_model, apply_admission_cap=False,
    ):
        needs_source = (
            total_computed_tokens > 0
            and not new_computed_blocks
            and request_id not in manager._allocated_block_reqs
        )
        if needs_source:
            # Present the covered prefix to the base predictor. Both the
            # upstream manager and Ascend's override then count the live block
            # while we explicitly account for the private restore source.
            new_computed_blocks = (manager.block_pool.null_block,) * (
                total_computed_tokens // manager.block_size
            )
        return original_count(
            request_id, num_tokens, new_computed_blocks, total_computed_tokens,
            num_tokens_main_model, apply_admission_cap=apply_admission_cap,
        ) + int(needs_source)

    def skip_native_cache(*args, **kwargs):
        pass

    manager.allocate_new_computed_blocks = allocate
    manager.get_num_blocks_to_allocate = count
    manager.cache_blocks = skip_native_cache


def install_sparse_cache(
    scheduler, runtime: SparseCacheScheduler, mamba_ids: list[int]
) -> None:
    coordinator = runtime.coordinator
    runtime.native_managers = tuple(
        coordinator.single_type_managers[group_id] for group_id in sorted(mamba_ids)
    )
    for manager in runtime.native_managers:
        _patch_mamba_manager(manager)
    coordinator.find_longest_cache_hit = runtime.find_longest_cache_hit

    original_split = scheduler._mamba_block_aligned_split
    original_schedule = scheduler.schedule
    original_update = scheduler.update_from_output
    original_lookup = scheduler.kv_cache_manager.get_computed_blocks
    original_reset = scheduler.kv_cache_manager.reset_prefix_cache
    original_shutdown = scheduler.shutdown

    def lookup(request, *args, **kwargs):
        runtime.lookup_overlap = 0
        runtime.lookup_native = False
        result = original_lookup(request, *args, **kwargs)
        runtime.set_request_overlap(request, result[1])
        return result

    def split(
        request, num_new_tokens, num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        tokens = original_split(
            request, num_new_tokens, num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
        start = (
            request.num_computed_tokens + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        return runtime.limit_prefill(request, start, tokens)

    def schedule(*args, **kwargs):
        runtime.lookup_pins = Counter()
        runtime.lookup_snapshot = None
        keep: Counter[CheckpointKey] = Counter()
        try:
            output = original_schedule(*args, **kwargs)
            plan = runtime.make_plan(output, scheduler.requests)
            if plan is not None:
                output.sparse_pc_plan = plan
            runtime.replan()
            if plan is not None:
                keep.update(key for key, _ in plan.restores.values())
            return output
        finally:
            runtime.release(runtime.lookup_pins - keep)
            runtime.lookup_pins = None

    def update(scheduler_output, *args, **kwargs):
        plan = getattr(scheduler_output, "sparse_pc_plan", None)
        try:
            if plan is not None:
                runtime.publish_native(plan, scheduler.requests)
            return original_update(scheduler_output, *args, **kwargs)
        finally:
            if plan is not None:
                runtime.finish_captures(plan)
                runtime.release(Counter(key for key, _ in plan.restores.values()))

    def reset(*args, **kwargs):
        result = original_reset(*args, **kwargs)
        if result:
            runtime.invalidate()
        return result

    def shutdown():
        try:
            return original_shutdown()
        finally:
            runtime.manager.shutdown()

    scheduler._mamba_block_aligned_split = split
    scheduler.schedule = schedule
    scheduler.update_from_output = update
    scheduler.kv_cache_manager.get_computed_blocks = lookup
    scheduler.kv_cache_manager.reset_prefix_cache = reset
    scheduler.shutdown = shutdown


def _patch_model_runner() -> None:
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    original_execute = NPUModelRunner.execute_model
    original_prepare = NPUModelRunner._prepare_inputs
    original_sample = NPUModelRunner.sample_tokens

    @wraps(original_execute)
    def execute(self, scheduler_output, *args, **kwargs):
        plan = getattr(scheduler_output, "sparse_pc_plan", None)
        worker = getattr(self, "_sparse_pc_worker", None)
        if worker is not None and worker.capture_directory is not None:
            if hasattr(worker, "poll_captures"):
                worker.poll_captures(blocking=False)
                worker.wait_inflight_on_current_stream()
            else:
                worker.finish_captures()
        if plan is None:
            return original_execute(self, scheduler_output, *args, **kwargs)
        if worker is None:
            self._sparse_pc_worker = worker = SparseCacheWorker(self, plan.budget)
        result = original_execute(self, scheduler_output, *args, **kwargs)
        if plan.native_captures:
            worker.validate_native_captures(plan, scheduler_output.num_scheduled_tokens)
        if plan.captures:
            worker.capture(
                plan, scheduler_output.num_scheduled_tokens,
                defer=result is None and self.execute_model_state is not None,
            )
        return result

    @wraps(original_sample)
    def sample(self, *args, **kwargs):
        worker = getattr(self, "_sparse_pc_worker", None)
        if worker is None or worker.capture_directory is None:
            return original_sample(self, *args, **kwargs)
        try:
            return original_sample(self, *args, **kwargs)
        finally:
            if getattr(self, "use_async_scheduling", False) and hasattr(worker, "poll_captures"):
                worker.poll_captures(blocking=False)
            else:
                worker.finish_captures()

    @wraps(original_prepare)
    def prepare(self, scheduler_output, *args, **kwargs):
        result = original_prepare(self, scheduler_output, *args, **kwargs)
        plan = getattr(scheduler_output, "sparse_pc_plan", None)
        if plan is not None and (plan.restores or plan.native_restores):
            # Input preparation has remapped acceptance counts. Restore before the
            # native align copy reads the state and the accepted-token offset.
            self._sparse_pc_worker.restore(plan)
        return result

    NPUModelRunner.execute_model = execute
    NPUModelRunner._prepare_inputs = prepare
    NPUModelRunner.sample_tokens = sample


def apply() -> None:
    """Install the runtime hooks once in each vLLM process."""
    if not envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED:
        return
    _preimport_ascend_ops()
    for name, patch in (("scheduler", _patch_scheduler), ("runner", _patch_model_runner)):
        if name in _APPLIED:
            continue
        try:
            patch()
        except (ImportError, AttributeError) as exc:
            logger.warning("Sparse prefix cache could not patch %s: %s", name, exc)
        else:
            _APPLIED.add(name)
