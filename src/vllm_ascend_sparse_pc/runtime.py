# SPDX-License-Identifier: Apache-2.0
"""Schedule, publish and restore live GDN checkpoints."""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import lcm
from multiprocessing import get_context
from time import perf_counter
from typing import Any

from vllm_ascend_sparse_pc import envs
from vllm_ascend_sparse_pc.checkpoint import PrefixCheckpointStore, RecurrentCheckpoint
from vllm_ascend_sparse_pc.runner import capture_checkpoint_state, restore_checkpoint_state
from vllm_ascend_sparse_pc.store import SparsePrefixCache
from vllm_ascend_sparse_pc.strategies import HistogramTracker

logger = logging.getLogger(f"vllm.{__name__}")
CheckpointKey = tuple[int, bytes]
CheckpointLocation = tuple[CheckpointKey, int]
_MAX_INFLIGHT_CAPTURE_BATCHES = 4
_MAX_FREE_PINNED_BUFFERS = 4


@dataclass(frozen=True)
class NativeCapture:
    key: CheckpointKey
    position: int
    block_ids: tuple[int, ...]
    preemptions: int
    ticket: int


@dataclass(frozen=True)
class CheckpointDirectory:
    """Shared metadata. The tensors stay in the worker that captured them."""

    workers: Any
    pins: Any
    generation: Any
    lock: Any
    native_ready: Any
    evictions: Any = None

    def __deepcopy__(self, memo):
        # Ascend copies SchedulerOutput on the MTP startup path. Its copy
        # must keep the live manager proxies, including the uncopyable lock.
        return self


@dataclass
class CheckpointPlan:
    captures: dict[str, CheckpointLocation]
    restores: dict[str, CheckpointLocation]
    directory: CheckpointDirectory
    budget: int
    shared_captures: set[CheckpointKey] = field(default_factory=set)
    native_captures: dict[str, NativeCapture] = field(default_factory=dict)
    native_restores: dict[str, int] = field(default_factory=dict)
    step_id: int = 0


@dataclass
class _InflightCapture:
    step_id: int
    directory: CheckpointDirectory
    items: list[tuple[CheckpointKey, RecurrentCheckpoint, bool]]
    total_bytes: int
    event: Any


class SparseCacheScheduler:
    def __init__(
        self, coordinator, worker_count: int, attention_groups, speculative_tokens: int = 0
    ) -> None:
        self.coordinator = coordinator
        self.attention_groups = attention_groups
        self.speculative_tokens = speculative_tokens
        self.alignment = lcm(coordinator.lcm_block_size, coordinator.hash_block_size)
        self.all_workers = (1 << worker_count) - 1
        interval = envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_CHECKPOINT_INTERVAL
        interval_blocks = (interval + self.alignment - 1) // self.alignment
        self.interval = max(1, interval_blocks) * self.alignment
        self.budget = max(0, int(envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_BUDGET_GB * 1024**3))
        self.lookups = self.attention_tokens = self.candidate_tokens = 0
        self.admitted_attention_tokens = self.dispatched_reused_tokens = 0
        self.dispatched_restores = self.max_restore_position = 0
        self.prefill_splits = self.planned_captures = self.logged_lookups = 0
        self.new_prompt_tokens = self.new_overlap_tokens = self.new_restore_tokens = 0
        self.resumed_restore_tokens = 0
        self.native_restore_tokens = self.native_checkpoints = 0
        self.planned_native_checkpoints = 0
        self.lookup_overlap = 0
        self.lookup_native = False
        self.native_managers = ()
        self.lookup_pins: Counter[CheckpointKey] | None = None
        self.lookup_snapshot: dict[CheckpointKey, int] | None = None
        self.pending_captures: set[CheckpointKey] = set()
        self.pending_native_captures: set[CheckpointKey] = set()
        self.plan_seq = 0
        self.generation = 0
        self.tracker = None
        strategy = envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY
        if strategy == "hist_exp_decay":
            self.tracker = HistogramTracker(
                max_len=coordinator.max_model_len,
                budget=envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_NUM_CHECKPOINTS,
                mode="exp_decay",
                gamma=envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_GAMMA,
                replan_interval=max(1, envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_REPLAN_INTERVAL),
                alpha=envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_LAPLACE_ALPHA,
                bin_size=lcm(self.alignment, max(1, envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_BIN_SIZE)),
                adaptive_backtrack=True,
                attn_weight=envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_RECOMPUTE_ATTN_WEIGHT,
            )
            self.next_replan = max(1, envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_WARMUP_REQUESTS)
        elif strategy != "fixed_interval":
            raise ValueError(f"Unknown sparse prefix cache strategy {strategy!r}")

        # Spawn even when vLLM uses fork: this engine may already own an NPU context.
        self.manager = get_context("spawn").Manager()
        self.directory = CheckpointDirectory(
            self.manager.dict(), self.manager.dict(), self.manager.Value("i", 0),
            self.manager.RLock(), self.manager.dict(), self.manager.dict(),
        )

    def key(self, block_hashes, position: int) -> CheckpointKey:
        return self.generation, block_hashes[position // self.coordinator.hash_block_size - 1]

    def find_longest_cache_hit(self, block_hashes, max_cache_hit_length):
        coordinator = self.coordinator
        overlap = max_cache_hit_length
        attention_hits = {}
        for spec, group_ids, manager_cls, drop_tail in self.attention_groups:
            hashes = block_hashes
            if spec.block_size != coordinator.hash_block_size:
                from vllm.v1.core.kv_cache_utils import BlockHashListWithBlockSize

                hashes = BlockHashListWithBlockSize(
                    block_hashes, coordinator.hash_block_size, spec.block_size
                )
            # A shorter preceding group caps the hit. The MTP group still
            # needs one extra matching block for the native trailing-block drop.
            search_length = overlap
            if drop_tail:
                search_length = min(search_length + spec.block_size, max_cache_hit_length)
            blocks_by_group = manager_cls.find_longest_cache_hit(
                block_hashes=hashes,
                max_length=search_length,
                kv_cache_group_ids=group_ids,
                block_pool=coordinator.block_pool,
                kv_cache_spec=spec,
                drop_eagle_block=drop_tail,
                alignment_tokens=self.alignment,
                dcp_world_size=1,
                pcp_world_size=1,
            )
            overlap = min(overlap, len(blocks_by_group[0]) * spec.block_size)
            for group_id, blocks in zip(group_ids, blocks_by_group):
                attention_hits[group_id] = blocks, spec.block_size
            if not overlap:
                break
        native_position = 0
        native_blocks = ()
        for position in range(overlap // self.alignment * self.alignment, 0, -self.alignment):
            if not self.native_managers:
                break
            if blocks := self.get_native_blocks(block_hashes, position):
                native_position, native_blocks = position, blocks
                break
        cpu_position = self.reserve_hit(block_hashes, overlap, minimum=native_position)
        hit = max(cpu_position, native_position)
        self.lookup_native = native_position > cpu_position
        self.lookup_overlap = overlap
        self.lookups += 1
        self.attention_tokens += overlap
        self.candidate_tokens += hit
        hits = [[] for _ in coordinator.kv_cache_config.kv_cache_groups]
        for group_id, (blocks, block_size) in attention_hits.items():
            hits[group_id] = blocks[:hit // block_size]
        if self.lookup_native:
            for manager, block in zip(self.native_managers, native_blocks):
                hits[manager.kv_cache_group_id] = (
                    [coordinator.block_pool.null_block] * (hit // manager.block_size - 1) + [block]
                )
        return tuple(hits), hit

    def get_native_blocks(self, block_hashes, position: int):
        if not self.native_managers:
            return None
        return self.coordinator.block_pool.get_cached_block(
            self.key(block_hashes, position)[1],
            [manager.kv_cache_group_id for manager in self.native_managers],
        )

    def reserve_hit(self, block_hashes, overlap: int, minimum: int = 0) -> int:
        if overlap < minimum + self.alignment or self.lookup_pins is None:
            return 0
        directory = self.directory
        if self.lookup_snapshot is None:
            self.lookup_snapshot = directory.workers.copy()
        start = overlap // self.alignment * self.alignment
        for position in range(start, minimum, -self.alignment):
            key = self.key(block_hashes, position)
            if self.lookup_snapshot.get(key) != self.all_workers:
                continue
            with directory.lock:
                # A worker may have evicted the candidate since this step's snapshot.
                if directory.workers.get(key) == self.all_workers:
                    directory.pins[key] = directory.pins.get(key, 0) + 1
                    self.lookup_pins[key] += 1
                    return position
        return 0

    def release(self, counts: Counter[CheckpointKey]) -> None:
        if not counts:
            return
        directory = self.directory
        with directory.lock:
            for key, count in counts.items():
                remaining = directory.pins[key] - count
                if remaining == 0:
                    del directory.pins[key]
                else:
                    directory.pins[key] = remaining

    def invalidate(self) -> None:
        with self.directory.lock:
            self.generation += 1
            self.directory.generation.value = self.generation
            self.directory.workers.clear()
            self.directory.native_ready.clear()
            if self.directory.evictions is not None:
                self.directory.evictions.clear()
        self.lookup_snapshot = None
        self.pending_captures.clear()
        self.pending_native_captures.clear()

    def _best_dp_target(self, request, hit: int) -> int:
        tracker = self.tracker
        if tracker is None or tracker._dp_result is None:
            return 0
        positions = getattr(request, "_sparse_pc_positions", ())
        if not positions:
            return 0
        counts = tracker.counts
        bin_size = tracker.bin_size
        n_bins = len(counts)
        best_pos = 0
        best_mass = 0.0
        for idx, pos in enumerate(positions):
            if pos < hit + self.interval or pos > request.num_prompt_tokens:
                continue
            start_bin = min(pos // bin_size, n_bins - 1)
            end_bin = (
                min(positions[idx + 1] // bin_size, n_bins)
                if idx + 1 < len(positions)
                else n_bins
            )
            mass = float(counts[start_bin:end_bin].sum())
            if mass > best_mass or (mass == best_mass and mass > 0.0 and pos > best_pos):
                best_mass = mass
                best_pos = pos
        return best_pos

    def set_request_overlap(self, request, hit: int) -> None:
        # Request owns the hint across chunks. A new lookup also resets it on
        # admission retries or after preemption.
        request._sparse_pc_overlap = self.lookup_overlap
        request._sparse_pc_native_hit = self.lookup_native
        request._sparse_pc_last_checkpoint = hit
        if self.tracker is not None:
            positions = self.tracker.get_positions(request.num_prompt_tokens, replan=False)
            request._sparse_pc_positions = tuple(sorted({
                pos // self.alignment * self.alignment for pos in positions if pos >= self.alignment
            }))
        else:
            request._sparse_pc_positions = ()
        target = min(self.lookup_overlap, request.num_prompt_tokens)
        target = target // self.alignment * self.alignment
        request._sparse_pc_target = target if target - hit >= self.interval else 0
        request._sparse_pc_dp_target = (
            0 if request._sparse_pc_target else self._best_dp_target(request, hit)
        )

    def cpu_checkpoint_exists(self, request, position: int) -> bool:
        key = self.key(request.block_hashes, position)
        if key in self.pending_captures:
            return True
        if self.lookup_snapshot is None:
            self.lookup_snapshot = self.directory.workers.copy()
        return self.lookup_snapshot.get(key) == self.all_workers

    def native_checkpoint_exists(self, request, position: int) -> bool:
        key = self.key(request.block_hashes, position)
        if key in self.pending_native_captures:
            return True
        return bool(self.get_native_blocks(request.block_hashes, position))

    def checkpoint_exists(self, request, position: int) -> bool:
        return (
            self.native_checkpoint_exists(request, position)
            or self.cpu_checkpoint_exists(request, position)
        )

    def can_split_at(self, request, start: int, target: int) -> bool:
        if request.has_encoder_inputs:
            return False
        # Keep decode-sized prompt rows and tails out of mixed MTP metadata.
        width = self.speculative_tokens + 1
        return not self.speculative_tokens or (
            target - start > width and not 0 < request.num_prompt_tokens - target <= width
        )

    def limit_prefill(self, request, start: int, tokens: int) -> int:
        request._sparse_pc_split_end = 0
        target = getattr(request, "_sparse_pc_target", 0)
        if (
            start < target < start + tokens
            and self.can_split_at(request, start, target)
            and not self.checkpoint_exists(request, target)
        ):
            # Materialize a prefix we have already seen. At most one extra cut
            # is needed for each admission.
            request._sparse_pc_split_end = target
            return target - start
        dp_target = getattr(request, "_sparse_pc_dp_target", 0)
        if (
            start < dp_target < start + tokens
            and self.can_split_at(request, start, dp_target)
            and not self.cpu_checkpoint_exists(request, dp_target)
        ):
            # After DP warmup solves an empirical overlap mode, place one
            # proactive split so the next request reuses it immediately.
            request._sparse_pc_split_end = dp_target
            return dp_target - start
        return tokens

    def make_plan(self, output, requests) -> CheckpointPlan | None:
        captures: dict[str, CheckpointLocation] = {}
        restores: dict[str, CheckpointLocation] = {}
        native_captures: dict[str, NativeCapture] = {}
        native_restores: dict[str, int] = {}
        shared_captures: set[CheckpointKey] = set()
        cached = output.scheduled_cached_reqs
        starts = dict(zip(cached.req_ids, cached.num_computed_tokens))
        new_starts = {
            req.req_id: req.num_computed_tokens for req in output.scheduled_new_reqs
        }
        starts.update(new_starts)
        for req_id, tokens in output.num_scheduled_tokens.items():
            request = requests[req_id]
            start = starts[req_id]
            end = start + tokens
            overlap = getattr(request, "_sparse_pc_overlap", 0)
            if req_id in new_starts or req_id in cached.resumed_req_ids:
                if start > 0:
                    if getattr(request, "_sparse_pc_native_hit", False):
                        native_restores[req_id] = start
                        self.native_restore_tokens += start
                    else:
                        key = self.key(request.block_hashes, start)
                        if not self.lookup_pins or self.lookup_pins[key] == 0:
                            raise RuntimeError("Sparse prefix cache scheduled an unreserved checkpoint")
                        restores[req_id] = key, start
                    self.dispatched_restores += 1
                    self.max_restore_position = max(self.max_restore_position, start)
                self.admitted_attention_tokens += overlap
                self.dispatched_reused_tokens += start
                if req_id in new_starts:
                    self.new_prompt_tokens += request.num_prompt_tokens
                    self.new_overlap_tokens += overlap
                    self.new_restore_tokens += start
                    if self.tracker is not None:
                        self.tracker.observe(overlap)
                else:
                    self.resumed_restore_tokens += start
            target = getattr(request, "_sparse_pc_target", 0)
            dp_target = getattr(request, "_sparse_pc_dp_target", 0)
            last_checkpoint = getattr(request, "_sparse_pc_last_checkpoint", 0)
            if end == getattr(request, "_sparse_pc_split_end", 0):
                self.prefill_splits += 1
            if target and end >= target:
                request._sparse_pc_target = 0
            if dp_target and end >= dp_target:
                request._sparse_pc_dp_target = 0
            at_target = bool(target and end == target)
            at_dp_target = bool(dp_target and end == dp_target)
            dp_solved = self.tracker is not None and self.tracker._dp_result is not None
            dp_boundary = (
                dp_solved
                and end > last_checkpoint
                and end in getattr(request, "_sparse_pc_positions", ())
            )
            cold_capture = not overlap and not last_checkpoint and end >= self.interval
            native_boundary = bool(self.native_managers) and (
                end - last_checkpoint >= self.interval or at_target or at_dp_target or dp_boundary
            )
            want_cpu = (
                at_target
                or at_dp_target
                or dp_boundary
                or (not self.native_managers and cold_capture)
            )
            if (
                tokens > 0
                and end <= request.num_prompt_tokens
                and not output.scheduled_spec_decode_tokens.get(req_id)
                # A short prompt row can be folded into speculative GDN
                # metadata in a mixed batch and write state into draft slots.
                and (not self.speculative_tokens or tokens > self.speculative_tokens + 1)
                and end % self.alignment == 0
                and (native_boundary or want_cpu)
            ):
                request._sparse_pc_last_checkpoint = end
                key = self.key(request.block_hashes, end)
                if native_boundary and not self.native_checkpoint_exists(request, end):
                    blocks = self.native_slots(req_id, end)
                    if blocks is not None:
                        self.planned_native_checkpoints += 1
                        native_captures[req_id] = NativeCapture(
                            key, end, tuple(block.block_id for block in blocks),
                            request.num_preemptions, self.planned_native_checkpoints,
                        )
                        self.pending_native_captures.add(key)
                if want_cpu and not self.cpu_checkpoint_exists(request, end):
                    captures[req_id] = key, end
                    if at_target:
                        shared_captures.add(key)
                    self.pending_captures.add(key)
        self.planned_captures += len(captures)
        if self.lookups - self.logged_lookups >= 100:
            self.logged_lookups = self.lookups
            logger.info(
                "Sparse prefix cache after %d lookups: attention overlap tokens=%d, "
                "candidate hit tokens=%d, admitted overlap tokens=%d, "
                "scheduled restore tokens=%d, restores=%d, max restore position=%d, "
                "extra prefill splits=%d, planned captures=%d, "
                "new prompt tokens=%d, new overlap tokens=%d, new restore tokens=%d, "
                "resumed restore tokens=%d, native restore tokens=%d, "
                "planned native checkpoints=%d, native checkpoints=%d.",
                self.lookups, self.attention_tokens, self.candidate_tokens,
                self.admitted_attention_tokens, self.dispatched_reused_tokens,
                self.dispatched_restores, self.max_restore_position,
                self.prefill_splits, self.planned_captures,
                self.new_prompt_tokens, self.new_overlap_tokens,
                self.new_restore_tokens, self.resumed_restore_tokens,
                self.native_restore_tokens, self.planned_native_checkpoints, self.native_checkpoints,
            )
        if captures or restores or native_captures or native_restores:
            if native_captures:
                self.directory.native_ready.update({
                    capture.ticket: 0 for capture in native_captures.values()
                })
            step_id = 0
            if captures:
                self.plan_seq += 1
                step_id = self.plan_seq
            return CheckpointPlan(
                captures, restores, self.directory, self.budget, shared_captures,
                native_captures=native_captures, native_restores=native_restores,
                step_id=step_id,
            )
        return None

    def native_slots(self, req_id: str, position: int):
        slots = []
        for manager in self.native_managers:
            blocks = manager.req_to_blocks.get(req_id, ())
            index = position // manager.block_size - 1
            if not 0 <= index < len(blocks) or blocks[index].is_null or blocks[index].block_hash is not None:
                return None
            slots.append(blocks[index])
        return slots

    def publish_native(self, plan: CheckpointPlan, requests) -> None:
        for req_id, capture in plan.native_captures.items():
            with self.directory.lock:
                ready = self.directory.native_ready.pop(capture.ticket, 0)
            request = requests.get(req_id)
            position = capture.position
            if (
                ready != self.all_workers or request is None or capture.key[0] != self.generation
                or request.num_preemptions != capture.preemptions
                or len(request.block_hashes) < position // self.coordinator.hash_block_size
                or self.key(request.block_hashes, position) != capture.key
            ):
                continue
            slots = self.native_slots(req_id, position)
            if not slots or tuple(block.block_id for block in slots) != capture.block_ids:
                continue
            if self.get_native_blocks(request.block_hashes, position):
                continue
            # Register only the completed state slot. Unselected states and
            # MTP draft slots never enter the Mamba prefix hash map.
            for manager in self.native_managers:
                end = position // manager.block_size
                manager.block_pool.cache_full_blocks(
                    request, manager.req_to_blocks[req_id], end - 1, end,
                    manager.block_size, manager.kv_cache_group_id,
                )
            self.native_checkpoints += 1

    def finish_captures(self, plan: CheckpointPlan) -> None:
        self.pending_captures.difference_update(key for key, _ in plan.captures.values())
        self.pending_native_captures.difference_update(
            capture.key for capture in plan.native_captures.values()
        )
        if plan.captures and plan.step_id and self.directory.evictions is not None:
            with self.directory.lock:
                for key, _ in plan.captures.values():
                    self.directory.evictions.pop((plan.step_id, key), None)

    def replan(self) -> None:
        tracker = self.tracker
        if tracker is None or tracker.n_obs < self.next_replan:
            return
        self.next_replan = tracker.n_obs + tracker.replan_interval
        if not tracker.counts[1:].any():
            return
        tracker.solve()
        tracker.histogram_log.clear()
        positions = tracker.get_positions(self.coordinator.max_model_len, replan=False)
        logger.info(
            "Sparse prefix cache planned checkpoints after %d observations: %s.",
            tracker.n_obs, positions,
        )


class SparseCacheWorker:
    def __init__(self, runner, budget: int) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.v1.kv_cache_interface import MambaSpec

        self.runner = runner
        self.cache = SparsePrefixCache(budget)
        self.rank_mask = 1 << get_tensor_model_parallel_rank()
        self.copy_funcs = runner.model.get_mamba_state_copy_func()
        self.pinned_copies = runner.device.type == "npu" and runner.pin_memory
        self.groups = {}
        self.checkpoint_bytes = 0
        self.capture_attempts = self.captured_bytes = self.capture_evictions = 0
        self.logged_capture_attempts = 0
        self.copy_submit_seconds = self.copy_wait_seconds = 0.0
        self.inflight_captures: deque[_InflightCapture] = deque()
        self.inflight_bytes = 0
        self.inflight_keys: set[CheckpointKey] = set()
        self.copy_stream = None
        self.free_buffers: list[RecurrentCheckpoint] = []
        self.max_inflight_batches = _MAX_INFLIGHT_CAPTURE_BATCHES
        self.max_free_buffers = _MAX_FREE_PINNED_BUFFERS
        context = runner.compilation_config.static_forward_context
        layer_index = 0
        for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            if isinstance(group.kv_cache_spec, MambaSpec):
                layers = list(enumerate(group.layer_names, start=layer_index))
                self.groups[group_id] = group.kv_cache_spec, layers
                layer_index += len(layers)
                for layer_name in group.layer_names:
                    for state in context[layer_name].kv_cache:
                        self.checkpoint_bytes += state[0].numel() * state.element_size()
        if not self.groups:
            raise RuntimeError("Sparse prefix cache worker has no GDN cache groups")
        if self.checkpoint_bytes > 0 and budget > 0:
            self.max_free_buffers = min(
                _MAX_FREE_PINNED_BUFFERS, max(1, budget // self.checkpoint_bytes)
            )
        logger.info(
            "Sparse prefix cache worker enabled (CPU budget=%d bytes, "
            "bytes per checkpoint=%d, pinned copies=%s).",
            budget, self.checkpoint_bytes, self.pinned_copies,
        )

    @property
    def capture_directory(self) -> CheckpointDirectory | None:
        return self.inflight_captures[0].directory if self.inflight_captures else None

    @property
    def capture_batch_bytes(self) -> int:
        return self.inflight_bytes

    def _is_recyclable_checkpoint(self, checkpoint: RecurrentCheckpoint) -> bool:
        tensors = tuple(checkpoint.recurrent_states.values()) + tuple(checkpoint.conv_states.values())
        if not tensors:
            return False
        return all(
            callable(getattr(tensor, "is_pinned", None)) and tensor.is_pinned()
            for tensor in tensors
        )

    def _recycle_stores(self, stores: Iterable[PrefixCheckpointStore]) -> None:
        if not self.pinned_copies:
            return
        for store in stores:
            for checkpoint in store.checkpoints.values():
                if len(self.free_buffers) >= self.max_free_buffers:
                    return
                if self._is_recyclable_checkpoint(checkpoint):
                    self.free_buffers.append(checkpoint)

    def _acquire_buffer(self) -> RecurrentCheckpoint | None:
        if self.pinned_copies and self.free_buffers:
            return self.free_buffers.pop()
        return None

    def _clear_worker_keys(
        self, directory: CheckpointDirectory, keys: Iterable[CheckpointKey],
    ) -> None:
        for old_key in keys:
            workers = directory.workers.get(old_key, 0) & ~self.rank_mask
            if workers:
                directory.workers[old_key] = workers
            else:
                directory.workers.pop(old_key, None)

    def _maybe_log_worker_stats(self) -> None:
        if self.capture_attempts - self.logged_capture_attempts < 32:
            return
        self.logged_capture_attempts = self.capture_attempts
        logger.info(
            "Sparse prefix cache worker rank_mask=%d after %d capture plans: "
            "copied CPU bytes=%d, copy submit seconds=%.3f, copy wait seconds=%.3f, "
            "evictions=%d, retained bytes=%d, shared bytes=%d, bytes per checkpoint=%d.",
            self.rank_mask, self.capture_attempts, self.captured_bytes,
            self.copy_submit_seconds, self.copy_wait_seconds, self.capture_evictions,
            self.cache.gdn_used, self.cache.reused_bytes, self.checkpoint_bytes,
        )

    def state_blocks(self, req_id: str, position: int):
        request = self.runner.requests[req_id]
        context = self.runner.compilation_config.static_forward_context
        for group_id, (spec, layers) in self.groups.items():
            block_ids = request.block_ids[group_id]
            if position % spec.block_size:
                raise RuntimeError(f"Unaligned sparse GDN checkpoint at token {position}")
            index = position // spec.block_size - 1
            if not 0 <= index < len(block_ids) or block_ids[index] <= 0:
                raise RuntimeError(f"Missing private GDN cache block at token {position}")
            caches = {}
            for layer_index, layer_name in layers:
                conv, recurrent = context[layer_name].kv_cache
                caches[layer_index] = conv, recurrent
            yield caches, block_ids, index

    def restore(self, plan: CheckpointPlan) -> None:
        batch = self.runner.input_batch
        # The native align copy follows on the same stream. The scheduler keeps
        # the source checkpoint pinned until the dispatched step finishes.
        for req_id, (key, position) in plan.restores.items():
            store = self.cache.get(key)
            if store is None:
                raise RuntimeError(f"Pinned sparse GDN checkpoint is missing at token {position}")
            if self.runner.requests[req_id].num_computed_tokens != position:
                raise RuntimeError(f"Sparse GDN restore boundary changed at token {position}")
            checkpoint = store.checkpoints[position]
            for caches, block_ids, index in self.state_blocks(req_id, position):
                restore_checkpoint_state(
                    checkpoint, caches, block_ids, index, self.copy_funcs,
                    non_blocking=self.pinned_copies,
                )
            # The checkpoint is a committed state in the base slot. A previous
            # decode row's acceptance offset would select uninitialized slots.
            batch.num_accepted_tokens_cpu[batch.req_id_to_index[req_id]] = 1
            self.cache.mark_reused(key)
        for req_id, position in plan.native_restores.items():
            if self.runner.requests[req_id].num_computed_tokens != position:
                raise RuntimeError(f"Native GDN restore boundary changed at token {position}")
            batch.num_accepted_tokens_cpu[batch.req_id_to_index[req_id]] = 1

    def validate_native_captures(
        self, plan: CheckpointPlan, scheduled_tokens: Mapping[str, int],
    ) -> None:
        valid = []
        for req_id, capture in plan.native_captures.items():
            request = self.runner.requests[req_id]
            position = capture.position
            if request.num_computed_tokens + scheduled_tokens[req_id] != position:
                continue
            block_ids = []
            for group_id, (spec, _) in self.groups.items():
                index = position // spec.block_size - 1
                if (
                    index != self.runner.mamba_state_idx.get(req_id)
                    or not 0 <= index < len(request.block_ids[group_id])
                ):
                    break
                block_ids.append(request.block_ids[group_id][index])
            if tuple(block_ids) == capture.block_ids:
                valid.append(capture.ticket)
        if valid:
            directory = plan.directory
            with directory.lock:
                for ticket in valid:
                    ready = directory.native_ready.get(ticket)
                    if ready is not None:
                        directory.native_ready[ticket] = ready | self.rank_mask

    def wait_inflight_on_current_stream(self) -> None:
        """Order next-step compute after any still-running D2H copy on NPU."""
        if not self.pinned_copies or self.copy_stream is None or not self.inflight_captures:
            return
        import torch

        compute_stream = torch.npu.current_stream(self.runner.device)
        wait_event = getattr(compute_stream, "wait_event", None)
        if wait_event is None:
            return
        for entry in self.inflight_captures:
            if entry.event is not None:
                wait_event(entry.event)

    def _finish_one(self, *, blocking: bool) -> bool:
        entry = self.inflight_captures[0]
        if entry.event is not None:
            query = getattr(entry.event, "query", None)
            if not blocking and query is not None:
                if not query():
                    return False
            else:
                started = perf_counter()
                entry.event.synchronize()
                self.copy_wait_seconds += perf_counter() - started
        self.inflight_captures.popleft()
        self.inflight_bytes -= entry.total_bytes
        for key, _, _ in entry.items:
            self.inflight_keys.discard(key)
        directory = entry.directory
        if entry.items:
            with directory.lock:
                generation = directory.generation.value
                protected = directory.pins.copy()
                for key, checkpoint, shared in entry.items:
                    if key[0] != generation:
                        if (
                            self.pinned_copies
                            and len(self.free_buffers) < self.max_free_buffers
                            and self._is_recyclable_checkpoint(checkpoint)
                        ):
                            self.free_buffers.append(checkpoint)
                        continue
                    extra_evicted = self.cache.put(
                        key,
                        PrefixCheckpointStore({checkpoint.position: checkpoint}),
                        protected=protected,
                        shared=shared,
                    )
                    if extra_evicted:
                        self._clear_worker_keys(directory, extra_evicted)
                        self.capture_evictions += len(extra_evicted)
                    if self.cache.get(key) is not None:
                        directory.workers[key] = directory.workers.get(key, 0) | self.rank_mask
                    elif (
                        self.pinned_copies
                        and len(self.free_buffers) < self.max_free_buffers
                        and self._is_recyclable_checkpoint(checkpoint)
                    ):
                        self.free_buffers.append(checkpoint)
        self._maybe_log_worker_stats()
        return True

    def poll_captures(self, *, blocking: bool = False) -> int:
        finished = 0
        while self.inflight_captures:
            if not self._finish_one(blocking=blocking):
                break
            finished += 1
        return finished

    def finish_captures(self, *, blocking: bool = True) -> None:
        self.poll_captures(blocking=blocking)
        self._maybe_log_worker_stats()

    def _evict_for_capture(
        self,
        step_id: int,
        key: CheckpointKey,
        required_bytes: int,
        directory: CheckpointDirectory,
        *,
        shared: bool,
    ) -> bool:
        evictions = directory.evictions
        evict_slot = (step_id, key) if step_id and evictions is not None else None
        while True:
            with directory.lock:
                if evict_slot is not None and evict_slot in evictions:
                    decision = evictions[evict_slot]
                    if decision is None:
                        return False
                    missing_inflight = [k for k in decision if k in self.inflight_keys]
                    if not missing_inflight:
                        removed_stores = self.cache.evict_keys(decision)
                        self._recycle_stores(removed_stores)
                        self._clear_worker_keys(directory, decision)
                        self.capture_evictions += len(decision)
                        return True
                else:
                    removed = self.cache.pop_room(
                        key, required_bytes, directory.pins.copy(), shared=shared,
                    )
                    if evict_slot is not None:
                        evictions[evict_slot] = (
                            None if removed is None else tuple(k for k, _ in removed)
                        )
                    if removed is None:
                        return False
                    evicted_keys = [k for k, _ in removed]
                    self._recycle_stores(store for _, store in removed)
                    self._clear_worker_keys(directory, evicted_keys)
                    self.capture_evictions += len(evicted_keys)
                    return True
            # Another rank decided to evict a key whose earlier capture has not
            # yet finished draining on this rank. Drain without holding the lock.
            if not self.inflight_captures:
                return False
            self._finish_one(blocking=True)

    def capture(
        self, plan: CheckpointPlan, scheduled_tokens: Mapping[str, int], *, defer: bool = False,
    ) -> None:
        self.poll_captures(blocking=False)
        while len(self.inflight_captures) >= self.max_inflight_batches:
            self._finish_one(blocking=True)

        batch: list[tuple[CheckpointKey, RecurrentCheckpoint, bool]] = []
        batch_bytes = 0
        capture_event = None
        if self.pinned_copies:
            import torch

            compute_stream = torch.npu.current_stream(self.runner.device)
            if (
                self.copy_stream is None
                and hasattr(torch.npu, "Stream")
                and hasattr(torch.npu, "stream")
            ):
                self.copy_stream = torch.npu.Stream(device=self.runner.device)
            if self.copy_stream is not None:
                forward_event = torch.npu.Event()
                forward_event.record(compute_stream)
                self.copy_stream.wait_event(forward_event)
                with torch.npu.stream(self.copy_stream):
                    for req_id, (key, position) in plan.captures.items():
                        item = self._capture_one(
                            req_id, key, position, scheduled_tokens[req_id], plan, batch_bytes,
                        )
                        self.capture_attempts += 1
                        if item is not None:
                            batch.append(item)
                            batch_bytes += item[1].num_bytes()
                    if batch:
                        capture_event = torch.npu.Event()
                        capture_event.record(self.copy_stream)
            else:
                for req_id, (key, position) in plan.captures.items():
                    item = self._capture_one(
                        req_id, key, position, scheduled_tokens[req_id], plan, batch_bytes,
                    )
                    self.capture_attempts += 1
                    if item is not None:
                        batch.append(item)
                        batch_bytes += item[1].num_bytes()
                if batch:
                    capture_event = torch.npu.Event()
                    capture_event.record(compute_stream)
        else:
            for req_id, (key, position) in plan.captures.items():
                item = self._capture_one(
                    req_id, key, position, scheduled_tokens[req_id], plan, batch_bytes,
                )
                self.capture_attempts += 1
                if item is not None:
                    batch.append(item)
                    batch_bytes += item[1].num_bytes()

        if batch:
            self.inflight_captures.append(
                _InflightCapture(plan.step_id, plan.directory, batch, batch_bytes, capture_event)
            )
            self.inflight_bytes += batch_bytes
            for key, _, _ in batch:
                self.inflight_keys.add(key)
        if not defer:
            self.finish_captures(blocking=True)
        elif not batch:
            self._maybe_log_worker_stats()

    def _capture_one(
        self,
        req_id: str,
        key: CheckpointKey,
        position: int,
        tokens: int,
        plan: CheckpointPlan,
        batch_bytes: int,
    ) -> tuple[CheckpointKey, RecurrentCheckpoint, bool] | None:
        directory = plan.directory
        shared = key in plan.shared_captures
        if self.cache.get(key) is not None:
            if shared:
                self.cache.mark_reused(key)
            return None
        if key in self.inflight_keys:
            return None
        if self.runner.requests[req_id].num_computed_tokens + tokens != position:
            # Async scheduling may correct optimistic lengths after forward.
            return None
        while (
            self.inflight_captures
            and self.inflight_bytes + batch_bytes + self.checkpoint_bytes > self.cache.gdn_budget
        ):
            self._finish_one(blocking=True)
        required_bytes = self.inflight_bytes + batch_bytes + self.checkpoint_bytes
        if self.cache.gdn_used + required_bytes > self.cache.gdn_budget:
            if not self._evict_for_capture(
                plan.step_id, key, required_bytes, directory, shared=shared,
            ):
                return None
        reuse = self._acquire_buffer()
        started = perf_counter()
        recurrent, conv = {}, {}
        for caches, block_ids, index in self.state_blocks(req_id, position):
            if index != self.runner.mamba_state_idx.get(req_id):
                raise RuntimeError(f"GDN running state does not end at token {position}")
            if reuse is not None:
                recurrent_part, conv_part = capture_checkpoint_state(
                    caches, block_ids, index, self.copy_funcs,
                    device="cpu", pinned=self.pinned_copies, reuse=reuse,
                )
            else:
                recurrent_part, conv_part = capture_checkpoint_state(
                    caches, block_ids, index, self.copy_funcs,
                    device="cpu", pinned=self.pinned_copies,
                )
            recurrent.update(recurrent_part)
            conv.update(conv_part)
        self.copy_submit_seconds += perf_counter() - started
        checkpoint = RecurrentCheckpoint(position, recurrent, conv)
        self.captured_bytes += checkpoint.num_bytes()
        return key, checkpoint, shared
