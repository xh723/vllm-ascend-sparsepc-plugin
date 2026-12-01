# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the scheduler and checkpoint lifecycle."""

from collections import Counter
from multiprocessing import get_context
from os import environ
from pickle import dumps, loads
from types import SimpleNamespace as Data
from unittest import TestCase
from unittest.mock import patch

from vllm_ascend_sparse_pc.checkpoint import PrefixCheckpointStore, RecurrentCheckpoint
from vllm_ascend_sparse_pc.patch import _patch_mamba_manager
from vllm_ascend_sparse_pc.runtime import (
    CheckpointPlan,
    SparseCacheScheduler,
    SparseCacheWorker,
)
from vllm_ascend_sparse_pc.store import SparsePrefixCache


class Tensor:
    def __init__(self, size):
        self.size = size

    def nelement(self):
        return self.size

    def element_size(self):
        return 1


def snapshot(position, size):
    return PrefixCheckpointStore(
        {position: RecurrentCheckpoint(position, {"gdn": Tensor(size)}, {})}
    )


def capture_in_worker(serialized_plan, rank):
    plan = loads(serialized_plan)
    worker = SparseCacheWorker.__new__(SparseCacheWorker)
    worker.cache = SparsePrefixCache(plan.budget)
    worker.rank_mask = 1 << rank
    worker.copy_funcs = None
    worker.runner = Data(mamba_state_idx={"req": 0})
    worker.state_blocks = lambda req_id, position: [({}, [2], 0)]
    with patch(
        "vllm_ascend_sparse_pc.runtime.capture_checkpoint_state",
        return_value=({"gdn": Tensor(plan.budget)}, {}),
    ) as copy:
        worker.capture(plan)
        copy.assert_called_once_with({}, [2], 0, None, device="cpu")


class AttentionManager:
    @classmethod
    def find_longest_cache_hit(cls, **kwargs):
        size = kwargs["kv_cache_spec"].block_size
        return ([1, 2, 3][: kwargs["max_length"] // size],)


class TestRuntime(TestCase):
    def make_scheduler(self):
        coordinator = Data(
            lcm_block_size=512,
            hash_block_size=512,
            max_model_len=4096,
            kv_cache_config=Data(kv_cache_groups=[None, None]),
            block_pool=None,
        )
        runtime = SparseCacheScheduler(
            coordinator, 2, (Data(block_size=512), [0], AttentionManager)
        )
        self.addCleanup(runtime.manager.shutdown)
        return runtime

    def test_fifo_replacement_and_reserved_budget(self):
        cache = SparsePrefixCache(10)
        cache.put("a", snapshot(512, 4))
        cache.put("b", snapshot(512, 4))
        self.assertEqual(cache.put("a", snapshot(512, 5)), [])
        self.assertEqual(cache.gdn_used, 9)
        self.assertEqual(cache.put("c", snapshot(512, 7), protected={"a"}), [])
        self.assertEqual(list(cache.entries), ["b", "a"])
        self.assertEqual(cache.put("c", snapshot(512, 5), protected={"a"}), ["b"])
        self.assertEqual(cache.gdn_used, 10)
        cache.put("oversized", snapshot(512, 11))
        self.assertNotIn("oversized", cache.entries)

    def test_resume_requires_all_ranks_and_trims_attention(self):
        runtime = self.make_scheduler()
        directory = runtime.directory
        hashes = [b"first", b"shared", b"last"]
        key = runtime.key(hashes, 1024)
        plan = CheckpointPlan({"req": (key, 1024)}, {}, directory, 16)
        runtime.lookup_pins = Counter()
        context = get_context("spawn")
        for rank in range(2):
            child = context.Process(target=capture_in_worker, args=(dumps(plan), rank))
            child.start()
            try:
                child.join(15)
                self.assertEqual(child.exitcode, 0)
            finally:
                if child.is_alive():
                    child.terminate()
                    child.join()
                child.close()
            hits, used = runtime.find_longest_cache_hit(hashes, 1800)
            self.assertEqual((hits, used), (([], []), 0) if rank == 0 else (([1, 2], []), 1024))
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 512), (([], []), 0))
        # Changing an input component changes the chained native block hash.
        self.assertEqual(runtime.find_longest_cache_hit([b"other"] * 3, 1800)[1], 0)
        self.assertEqual(directory.pins[key], 1)
        runtime.invalidate()
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1800)[1], 0)
        runtime.release(runtime.lookup_pins)
        self.assertEqual(dict(directory.pins), {})

    def test_exact_chunk_end_and_restore_plan(self):
        runtime = self.make_scheduler()
        runtime.positions = [512, 1536]
        hashes = [b"first", b"second", b"third"]
        request = Data(num_prompt_tokens=1800, block_hashes=hashes, has_encoder_inputs=False)
        self.assertEqual(runtime.limit_prefill(request, 0, 1800), 512)
        self.assertEqual(runtime.limit_prefill(request, 512, 1288), 1024)
        runtime.lookup_pins = Counter({runtime.key(hashes, 512): 1})
        output = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[512], resumed_req_ids={"req"}
            ),
            num_scheduled_tokens={"req": 1024},
        )
        plan = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan.restores, {"req": ((0, b"first"), 512)})
        self.assertEqual(plan.captures, {"req": ((0, b"third"), 1536)})
        output.num_scheduled_tokens["req"] = 1025
        self.assertEqual(runtime.make_plan(output, {"req": request}).captures, {})

    def test_exponential_placement_replans_and_keeps_existing_hits(self):
        with patch.dict(
            environ,
            {
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY": "hist_exp_decay",
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_WARMUP_REQUESTS": "1",
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_REPLAN_INTERVAL": "1",
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_NUM_CHECKPOINTS": "1",
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_LAPLACE_ALPHA": "0",
                "VLLM_ASCEND_SPARSE_PREFIX_CACHE_GAMMA": "0.1",
            },
        ):
            runtime = self.make_scheduler()
        hashes = [b"first", b"second", b"third"]
        key = runtime.key(hashes, 512)
        runtime.directory.workers[key] = runtime.all_workers
        runtime.lookup_pins = Counter()
        runtime.find_longest_cache_hit(hashes, 512)
        runtime.replan()
        self.assertEqual(runtime.positions, [512])
        runtime.find_longest_cache_hit(hashes, 1536)
        runtime.replan()
        self.assertEqual(runtime.positions, [1536])
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1536)[1], 512)
        runtime.release(runtime.lookup_pins)

    def test_mamba_allocation_accounts_for_private_source(self):
        null = object()

        def predict(_req, _tokens, blocks, computed, end, **_kwargs):
            # Mirrors Ascend's additional allocation for externally loaded state.
            return 1 + int(computed > len(blocks) * 512 and end > computed)

        def allocate(req, blocks, local, external):
            return req, blocks, local, external

        manager = Data(
            allocate_new_computed_blocks=allocate,
            get_num_blocks_to_allocate=predict,
            _allocated_block_reqs=set(),
            block_size=512,
            block_pool=Data(null_block=null),
        )
        _patch_mamba_manager(manager)
        self.assertEqual(manager.get_num_blocks_to_allocate("req", 2500, [], 1024, 2500), 2)
        self.assertEqual(manager.allocate_new_computed_blocks("req", [], 1024, 0), ("req", (), 0, 1024))
        self.assertIsNone(manager.cache_blocks("req", 2048))
