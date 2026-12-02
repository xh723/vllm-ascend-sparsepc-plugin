# SPDX-License-Identifier: Apache-2.0
"""Schedule, publish and restore live GDN checkpoints."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import lcm
from multiprocessing import get_context
from typing import Any

from vllm_ascend_sparse_pc import envs
from vllm_ascend_sparse_pc.checkpoint import PrefixCheckpointStore, RecurrentCheckpoint
from vllm_ascend_sparse_pc.runner import capture_checkpoint_state, restore_checkpoint_state
from vllm_ascend_sparse_pc.store import SparsePrefixCache
from vllm_ascend_sparse_pc.strategies import HistogramTracker

logger = logging.getLogger(__name__)
CheckpointKey = tuple[int, bytes]
CheckpointLocation = tuple[CheckpointKey, int]


@dataclass(frozen=True)
class CheckpointDirectory:
    """Shared metadata. The tensors stay in the worker that captured them."""

    workers: Any
    pins: Any
    generation: Any
    lock: Any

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
        self.positions: list[int] = []
        self.lookups = self.attention_tokens = self.reused_tokens = 0
        self.lookup_pins: Counter[CheckpointKey] | None = None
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
                adaptive_backtrack=False,
                attn_weight=envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_RECOMPUTE_ATTN_WEIGHT,
            )
            self.next_replan = max(1, envs.VLLM_ASCEND_SPARSE_PREFIX_CACHE_WARMUP_REQUESTS)
        elif strategy != "fixed_interval":
            raise ValueError(f"Unknown sparse prefix cache strategy {strategy!r}")

        # Spawn even when vLLM uses fork: this engine may already own an NPU context.
        self.manager = get_context("spawn").Manager()
        self.directory = CheckpointDirectory(
            self.manager.dict(), self.manager.dict(), self.manager.Value("i", 0),
            self.manager.RLock(),
        )
        logger.info(
            "Sparse prefix cache enabled (alignment=%d tokens, interval=%d tokens, "
            "CPU budget=%d bytes per worker, speculative_tokens=%d).",
            self.alignment, self.interval, self.budget, self.speculative_tokens,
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
        hit = self.reserve_hit(block_hashes, overlap)
        if self.tracker is not None:
            self.tracker.observe(overlap)
        self.lookups += 1
        self.attention_tokens += overlap
        self.reused_tokens += hit
        if self.lookups % 100 == 0:
            logger.info(
                "Sparse prefix cache after %d lookups: attention overlap tokens=%d, "
                "reused tokens=%d.",
                self.lookups, self.attention_tokens, self.reused_tokens,
            )
        hits = [[] for _ in coordinator.kv_cache_config.kv_cache_groups]
        for group_id, (blocks, block_size) in attention_hits.items():
            hits[group_id] = blocks[:hit // block_size]
        return tuple(hits), hit

    def reserve_hit(self, block_hashes, overlap: int) -> int:
        if overlap < self.alignment or self.lookup_pins is None:
            return 0
        directory = self.directory
        with directory.lock:
            available = directory.workers.copy()
            start = overlap // self.alignment * self.alignment
            for position in range(start, 0, -self.alignment):
                key = self.key(block_hashes, position)
                if available.get(key) == self.all_workers:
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

    def limit_prefill(self, request, start: int, tokens: int) -> int:
        end = start + tokens
        if start >= request.num_prompt_tokens or request.has_encoder_inputs:
            # The scheduler also enforces encoder-input and multimodal boundaries.
            return tokens
        if self.positions:
            index = bisect_right(self.positions, start)
            if index < len(self.positions):
                end = min(end, self.positions[index])
        else:
            end = min(end, (start // self.interval + 1) * self.interval)
        if self.speculative_tokens:
            # Extra splits must not create decode-sized chunks or tails.
            decode_width = self.speculative_tokens + 1
            if end - start <= decode_width or 0 < request.num_prompt_tokens - end <= decode_width:
                return tokens
        return end - start

    def make_plan(self, output, requests) -> CheckpointPlan | None:
        captures: dict[str, CheckpointLocation] = {}
        restores: dict[str, CheckpointLocation] = {}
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
            if start > 0 and (req_id in new_starts or req_id in cached.resumed_req_ids):
                key = self.key(request.block_hashes, start)
                if not self.lookup_pins or self.lookup_pins[key] == 0:
                    raise RuntimeError("Sparse prefix cache scheduled an unreserved checkpoint")
                restores[req_id] = key, start
            if (
                tokens > 0
                and end <= request.num_prompt_tokens
                and not output.scheduled_spec_decode_tokens.get(req_id)
                # A short prompt row can be folded into speculative GDN
                # metadata in a mixed batch and write state into draft slots.
                and (not self.speculative_tokens or tokens > self.speculative_tokens + 1)
                and end % self.alignment == 0
                and (end in self.positions if self.positions else end % self.interval == 0)
            ):
                captures[req_id] = self.key(request.block_hashes, end), end
        if captures or restores:
            return CheckpointPlan(captures, restores, self.directory, self.budget)
        return None

    def replan(self) -> None:
        tracker = self.tracker
        if tracker is None or tracker.n_obs < self.next_replan:
            return
        self.next_replan = tracker.n_obs + tracker.replan_interval
        if not tracker.counts[1:].any():
            return
        tracker.solve()
        tracker.histogram_log.clear()
        self.positions = tracker.get_positions(self.coordinator.max_model_len)
        logger.info(
            "Sparse prefix cache planned checkpoints after %d observations: %s.",
            tracker.n_obs, self.positions,
        )


class SparseCacheWorker:
    def __init__(self, runner, budget: int) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.v1.kv_cache_interface import MambaSpec

        self.runner = runner
        self.cache = SparsePrefixCache(budget)
        self.rank_mask = 1 << get_tensor_model_parallel_rank()
        self.copy_funcs = runner.model.get_mamba_state_copy_func()
        self.groups = {}
        layer_index = 0
        for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            if isinstance(group.kv_cache_spec, MambaSpec):
                layers = list(enumerate(group.layer_names, start=layer_index))
                self.groups[group_id] = group.kv_cache_spec, layers
                layer_index += len(layers)
        if not self.groups:
            raise RuntimeError("Sparse prefix cache worker has no GDN cache groups")
        logger.info("Sparse prefix cache worker enabled (CPU budget=%d bytes).", budget)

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
        for req_id, (key, position) in plan.restores.items():
            store = self.cache.get(key)
            if store is None:
                raise RuntimeError(f"Pinned sparse GDN checkpoint is missing at token {position}")
            if self.runner.requests[req_id].num_computed_tokens != position:
                raise RuntimeError(f"Sparse GDN restore boundary changed at token {position}")
            checkpoint = store.checkpoints[position]
            for caches, block_ids, index in self.state_blocks(req_id, position):
                restore_checkpoint_state(checkpoint, caches, block_ids, index, self.copy_funcs)
            # The checkpoint is a committed state in the base slot. A previous
            # decode row's acceptance offset would select uninitialized slots.
            batch.num_accepted_tokens_cpu[batch.req_id_to_index[req_id]] = 1

    def capture(self, plan: CheckpointPlan, scheduled_tokens: Mapping[str, int]) -> None:
        directory = plan.directory
        for req_id, (key, position) in plan.captures.items():
            if self.cache.get(key) is not None or self.cache.gdn_budget <= 0:
                continue
            request = self.runner.requests[req_id]
            if request.num_computed_tokens + scheduled_tokens[req_id] != position:
                # Async scheduling may correct optimistic lengths after forward.
                continue
            recurrent, conv = {}, {}
            for caches, block_ids, index in self.state_blocks(req_id, position):
                if index != self.runner.mamba_state_idx.get(req_id):
                    raise RuntimeError(f"GDN running state does not end at token {position}")
                recurrent_part, conv_part = capture_checkpoint_state(
                    caches, block_ids, index, self.copy_funcs, device="cpu"
                )
                recurrent.update(recurrent_part)
                conv.update(conv_part)
            checkpoint = RecurrentCheckpoint(position, recurrent, conv)
            with directory.lock:
                if key[0] != directory.generation.value:
                    continue
                evicted = self.cache.put(
                    key, PrefixCheckpointStore({position: checkpoint}),
                    protected=directory.pins.copy(),
                )
                for old_key in evicted:
                    workers = directory.workers.get(old_key, 0) & ~self.rank_mask
                    if workers:
                        directory.workers[old_key] = workers
                    else:
                        directory.workers.pop(old_key, None)
                if self.cache.get(key) is not None:
                    directory.workers[key] = directory.workers.get(key, 0) | self.rank_mask
