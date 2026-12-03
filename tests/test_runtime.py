# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the scheduler and checkpoint lifecycle."""

from collections import Counter, deque
from copy import deepcopy
from multiprocessing import get_context
from os import environ
from pickle import dumps, loads
from sys import modules
from types import SimpleNamespace as Data
from unittest import TestCase
from unittest.mock import patch

from vllm_ascend_sparse_pc.checkpoint import PrefixCheckpointStore, RecurrentCheckpoint
from vllm_ascend_sparse_pc.patch import (
    _patch_mamba_manager,
    _patch_model_runner,
    _supported_speculative_tokens,
)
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


def fake_capture_worker(budget, rank, checkpoint_bytes):
    worker = SparseCacheWorker.__new__(SparseCacheWorker)
    worker.cache = SparsePrefixCache(budget)
    worker.rank_mask = 1 << rank
    worker.checkpoint_bytes = checkpoint_bytes
    worker.capture_attempts = worker.captured_bytes = worker.capture_evictions = 0
    worker.logged_capture_attempts = 0
    worker.copy_submit_seconds = worker.copy_wait_seconds = 0.0
    worker.inflight_captures = deque()
    worker.inflight_bytes = 0
    worker.inflight_keys = set()
    worker.copy_stream = None
    worker.free_buffers = []
    worker.max_inflight_batches = 4
    worker.max_free_buffers = 4
    worker.copy_funcs = None
    worker.pinned_copies = False
    return worker


def capture_in_worker(serialized_plan, rank):
    plan = loads(serialized_plan)
    worker = fake_capture_worker(plan.budget, rank, plan.budget)
    worker.runner = Data(
        requests={"req": Data(num_computed_tokens=512)}, mamba_state_idx={"req": 0}
    )
    worker.state_blocks = lambda req_id, position: [({}, [2], 0)]
    with patch(
        "vllm_ascend_sparse_pc.runtime.capture_checkpoint_state",
        return_value=({"gdn": Tensor(plan.budget)}, {}),
    ) as copy:
        worker.capture(plan, {"req": 512})
        copy.assert_called_once_with({}, [2], 0, None, device="cpu", pinned=False)


class AttentionManager:
    @classmethod
    def find_longest_cache_hit(cls, **kwargs):
        size = kwargs["kv_cache_spec"].block_size
        group_ids = kwargs["kv_cache_group_ids"]
        blocks = [1, 2, 3][: kwargs["max_length"] // size]
        if kwargs["drop_eagle_block"]:
            blocks = blocks[:-1]
        return tuple([block + 3 * group for block in blocks] for group in group_ids)


class TestRuntime(TestCase):
    def make_scheduler(self, speculative_tokens=0, attention_groups=None):
        if attention_groups is None:
            attention_groups = [(Data(block_size=512), [0], AttentionManager, False)]
        num_attention_groups = sum(len(group_ids) for _, group_ids, _, _ in attention_groups)
        coordinator = Data(
            lcm_block_size=512,
            hash_block_size=512,
            max_model_len=4096,
            kv_cache_config=Data(kv_cache_groups=[None] * (num_attention_groups + 1)),
            block_pool=None,
        )
        runtime = SparseCacheScheduler(
            coordinator, 2, attention_groups, speculative_tokens=speculative_tokens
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

    def test_cold_captures_preserve_recent_shared_checkpoints_and_pins(self):
        cache = SparsePrefixCache(16)
        cache.put("popular", snapshot(512, 8))
        cache.mark_reused("popular")
        cache.put("cold", snapshot(512, 8))
        self.assertFalse(cache.can_admit("next", 8, {"cold"}, shared=False))
        self.assertEqual(cache.put("next", snapshot(512, 8)), ["cold"])
        self.assertEqual(cache.put("observed", snapshot(512, 8), shared=True), ["next"])
        self.assertEqual(list(cache.reused), ["observed"])
        self.assertEqual(cache.put("other", snapshot(512, 8)), ["popular"])
        self.assertEqual(cache.gdn_used, 16)
        self.assertEqual(cache.reused_bytes, 8)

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
            runtime.lookup_snapshot = None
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
        hashes = [b"first", b"second", b"third"]
        request = Data(num_prompt_tokens=1800, block_hashes=hashes, has_encoder_inputs=False)
        self.assertEqual(runtime.limit_prefill(request, 0, 1800), 1800)
        runtime.lookup_overlap = 1536
        runtime.set_request_overlap(request, 512)
        self.assertEqual(runtime.limit_prefill(request, 512, 1288), 1024)
        runtime.lookup_pins = Counter({runtime.key(hashes, 512): 1})
        output = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[512], resumed_req_ids={"req"}
            ),
            num_scheduled_tokens={"req": 1024},
            scheduled_spec_decode_tokens={},
        )
        plan = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan.restores, {"req": ((0, b"first"), 512)})
        self.assertEqual(plan.captures, {"req": ((0, b"third"), 1536)})
        self.assertEqual(runtime.dispatched_reused_tokens, 512)
        self.assertEqual(runtime.admitted_attention_tokens, 1536)
        self.assertEqual(runtime.prefill_splits, 1)
        self.assertEqual(runtime.limit_prefill(request, 1536, 264), 264)
        output.num_scheduled_tokens["req"] = 1025
        self.assertEqual(runtime.make_plan(output, {"req": request}).captures, {})

    def test_long_prefill_keeps_native_chunks_and_cuts_only_at_observed_prefix(self):
        runtime = self.make_scheduler(speculative_tokens=3)
        runtime.alignment = runtime.interval = runtime.coordinator.hash_block_size = 768
        hashes = [str(i).encode() for i in range(52)]
        request = Data(num_prompt_tokens=40000, block_hashes=hashes, has_encoder_inputs=False)
        output = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[0], resumed_req_ids=set()
            ),
            num_scheduled_tokens={"req": 16128},
            scheduled_spec_decode_tokens={},
        )
        self.assertEqual(runtime.limit_prefill(request, 0, 16128), 16128)
        plan = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan.captures["req"][1], 16128)

        runtime.lookup_overlap = 31488
        runtime.set_request_overlap(request, 0)
        output.scheduled_cached_reqs.num_computed_tokens = [0]
        self.assertEqual(runtime.limit_prefill(request, 0, 16128), 16128)
        self.assertIsNone(runtime.make_plan(output, {"req": request}))
        output.scheduled_cached_reqs.num_computed_tokens = [16128]
        output.num_scheduled_tokens["req"] = runtime.limit_prefill(request, 16128, 16128)
        self.assertEqual(output.num_scheduled_tokens["req"], 15360)
        self.assertEqual(runtime.make_plan(output, {"req": request}).captures["req"][1], 31488)
        output.scheduled_cached_reqs.num_computed_tokens = [31488]
        output.num_scheduled_tokens["req"] = runtime.limit_prefill(request, 31488, 7680)
        self.assertEqual(output.num_scheduled_tokens["req"], 7680)
        self.assertIsNone(runtime.make_plan(output, {"req": request}))
        self.assertEqual(runtime.prefill_splits, 1)
        self.assertEqual(runtime.planned_captures, 2)

    def test_cold_request_admits_one_capture_and_pending_keys_deduplicate(self):
        runtime = self.make_scheduler()
        request = Data(
            num_prompt_tokens=2048, block_hashes=[b"a", b"b", b"c", b"d"],
            has_encoder_inputs=False,
        )
        another = Data(**vars(request))
        output = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[0], resumed_req_ids=set()
            ),
            num_scheduled_tokens={"req": 512},
            scheduled_spec_decode_tokens={},
        )
        plan = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan.captures["req"][1], 512)
        self.assertIsNone(runtime.make_plan(output, {"req": another}))
        runtime.finish_captures(plan)
        output.scheduled_cached_reqs.num_computed_tokens = [512]
        self.assertIsNone(runtime.make_plan(output, {"req": request}))
        self.assertEqual(runtime.planned_captures, 1)

    def test_evicting_a_candidate_invalidates_the_step_snapshot(self):
        runtime = self.make_scheduler()
        hashes = [b"first", b"second"]
        key = runtime.key(hashes, 1024)
        runtime.directory.workers[key] = runtime.all_workers
        runtime.lookup_pins = Counter()
        self.assertEqual(runtime.reserve_hit(hashes, 1024), 1024)
        runtime.release(runtime.lookup_pins)
        runtime.lookup_pins.clear()
        del runtime.directory.workers[key]
        self.assertEqual(runtime.reserve_hit(hashes, 1024), 0)
        self.assertEqual(dict(runtime.directory.pins), {})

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
        self.assertEqual(runtime.tracker.n_obs, 0)
        runtime.tracker.observe(runtime.lookup_overlap)
        runtime.replan()
        self.assertEqual(runtime.tracker.get_positions(4096, replan=False), [512])
        runtime.find_longest_cache_hit(hashes, 1536)
        runtime.tracker.observe(runtime.lookup_overlap)
        runtime.replan()
        self.assertEqual(runtime.tracker.get_positions(4096, replan=False), [1536])
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1536)[1], 512)
        runtime.release(runtime.lookup_pins)

    def test_dp_proactively_cuts_after_solve_and_keeps_warmup_uncut(self):
        with patch.dict(environ, {
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY": "hist_exp_decay",
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_NUM_CHECKPOINTS": "1",
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_LAPLACE_ALPHA": "0",
        }):
            runtime = self.make_scheduler(speculative_tokens=3)
        request = Data(
            num_prompt_tokens=1800, block_hashes=[b"a", b"b", b"c"], has_encoder_inputs=False,
        )
        # During warmup (before first DP solve), cold prefills are not split.
        runtime.set_request_overlap(request, 0)
        self.assertEqual(runtime.limit_prefill(request, 0, 1800), 1800)

        runtime.tracker.observe(1536)
        runtime.tracker.solve()
        runtime.set_request_overlap(request, 0)
        self.assertEqual(request._sparse_pc_positions, (1536,))
        # Once solved, cold prefills cut once at the DP mode to persist it.
        self.assertEqual(runtime.limit_prefill(request, 0, 1800), 1536)

        # Observed attention overlap still takes priority over the DP hint.
        runtime.lookup_overlap = 1024
        runtime.set_request_overlap(request, 0)
        output = Data(
            scheduled_new_reqs=[Data(req_id="req", num_computed_tokens=0)],
            scheduled_cached_reqs=Data(req_ids=[], num_computed_tokens=[], resumed_req_ids=set()),
            num_scheduled_tokens={"req": runtime.limit_prefill(request, 0, 1800)},
            scheduled_spec_decode_tokens={},
        )
        plan = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan.captures, {"req": ((0, b"b"), 1024)})
        self.assertEqual(plan.shared_captures, {(0, b"b")})
        self.assertEqual(runtime.prefill_splits, 1)
        self.assertEqual(runtime.new_prompt_tokens, 1800)
        self.assertEqual(runtime.tracker.n_obs, 2)

    def test_native_checkpoint_publication_requires_exact_state_on_all_ranks(self):
        runtime = self.make_scheduler()
        hashes = [b"first", b"second", b"third"]
        null = Data(is_null=True, block_id=0)
        block = Data(is_null=False, block_id=41, block_hash=None)
        cached = {}

        def cache_full_blocks(request, blocks, start, end, block_size, group):
            self.assertEqual((start, end, block_size, group), (1, 2, 512, 1))
            key = request.block_hashes[end - 1]
            blocks[start].block_hash = key
            cached[key] = blocks[start]

        pool = Data(
            get_cached_block=lambda key, group_ids: [cached[key]] if key in cached else None,
            cache_full_blocks=cache_full_blocks,
            null_block=null,
        )
        runtime.coordinator.block_pool = pool
        runtime.native_managers = (Data(
            kv_cache_group_id=1, block_size=512, block_pool=pool,
            req_to_blocks={"source": [null, block]},
        ),)
        source = Data(num_prompt_tokens=1800, block_hashes=hashes, num_preemptions=0)
        runtime.set_request_overlap(source, 0)
        output = Data(
            scheduled_new_reqs=[Data(req_id="source", num_computed_tokens=0)],
            scheduled_cached_reqs=Data(req_ids=[], num_computed_tokens=[], resumed_req_ids=set()),
            num_scheduled_tokens={"source": 1024},
            scheduled_spec_decode_tokens={},
        )
        requests = {"source": source}
        plan = runtime.make_plan(output, requests)
        self.assertFalse(plan.captures)
        self.assertEqual(plan.native_captures["source"].block_ids, (41,))
        runner = Data(
            requests={"source": Data(num_computed_tokens=0, block_ids=[[], [0, 41]])},
            mamba_state_idx={"source": 1},
        )
        worker = fake_capture_worker(16, 0, 8)
        worker.runner = runner
        worker.groups = {1: (Data(block_size=512), [])}
        worker.validate_native_captures(plan, output.num_scheduled_tokens)
        worker.rank_mask = 2
        runner.requests["source"].num_computed_tokens = 1
        worker.validate_native_captures(plan, output.num_scheduled_tokens)
        runtime.publish_native(plan, requests)
        runtime.finish_captures(plan)
        self.assertEqual(cached, {})

        runtime.set_request_overlap(source, 0)
        new_plan = runtime.make_plan(output, requests)
        runner.requests["source"].num_computed_tokens = 0
        worker.validate_native_captures(plan, output.num_scheduled_tokens)
        self.assertEqual(runtime.directory.native_ready[new_plan.native_captures["source"].ticket], 0)
        for worker.rank_mask in (1, 2):
            worker.validate_native_captures(new_plan, output.num_scheduled_tokens)
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1800)[1], 0)
        runtime.publish_native(new_plan, requests)
        runtime.finish_captures(new_plan)
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1800), (([1, 2], [null, block]), 1024))
        self.assertTrue(runtime.lookup_native)
        runtime.set_request_overlap(source, 1024)
        output.scheduled_new_reqs[0].num_computed_tokens = 1024
        output.num_scheduled_tokens["source"] = 776
        restore_plan = runtime.make_plan(output, requests)
        self.assertEqual(restore_plan.native_restores, {"source": 1024})
        self.assertEqual(restore_plan.restores, {})
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1000)[1], 0)

        deeper = runtime.key(hashes, 1536)
        runtime.directory.workers[deeper] = runtime.all_workers
        runtime.lookup_pins = Counter()
        runtime.lookup_snapshot = None
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1800), (([1, 2, 3], []), 1536))
        self.assertFalse(runtime.lookup_native)
        runtime.release(runtime.lookup_pins)

    def test_mamba_allocation_accounts_for_private_source(self):
        null = object()

        def predict(_req, _tokens, blocks, computed, end, **_kwargs):
            # Mirrors Ascend's additional allocation for externally loaded state.
            return 1 + manager.num_speculative_blocks + int(
                computed > len(blocks) * 512 and end > computed
            )

        def allocate(req, blocks, local, external):
            return req, blocks, local, external

        manager = Data(
            allocate_new_computed_blocks=allocate,
            get_num_blocks_to_allocate=predict,
            _allocated_block_reqs=set(),
            num_speculative_blocks=3,
            block_size=512,
            block_pool=Data(null_block=null),
        )
        _patch_mamba_manager(manager)
        self.assertEqual(manager.get_num_blocks_to_allocate("req", 2500, [], 1024, 2500), 5)
        self.assertEqual(manager.allocate_new_computed_blocks("req", [], 1024, 0), ("req", (), 0, 1024))
        blocks = [null, object()]
        self.assertEqual(manager.allocate_new_computed_blocks("req", blocks, 1024, 0), ("req", blocks, 1024, 0))
        self.assertIsNone(manager.cache_blocks("req", 2048))

    def test_accepts_normalized_qwen_mtp_with_matching_state_slots(self):
        for method in ("qwen3_5_mtp", "mtp"):
            config = Data(method=method, num_speculative_tokens=3)
            self.assertEqual(_supported_speculative_tokens(config, 3), 3)
            self.assertIsNone(_supported_speculative_tokens(config, 0))
        self.assertIsNone(
            _supported_speculative_tokens(Data(method="eagle3", num_speculative_tokens=3), 3)
        )
        self.assertEqual(_supported_speculative_tokens(None, 0), 0)

    def test_mtp_drops_the_native_tail_and_trims_all_attention_groups(self):
        spec = Data(block_size=512)
        runtime = self.make_scheduler(
            speculative_tokens=3,
            attention_groups=[
                (spec, [0], AttentionManager, False),
                (spec, [1], AttentionManager, True),
            ],
        )
        hashes = [b"first", b"shared", b"last"]
        runtime.lookup_pins = Counter()
        for position in (1024, 1536):
            runtime.directory.workers[runtime.key(hashes, position)] = runtime.all_workers
        self.assertEqual(
            runtime.find_longest_cache_hit(hashes, 1536), (([1, 2], [4, 5], []), 1024)
        )
        self.assertEqual(runtime.find_longest_cache_hit(hashes, 1024), (([], [], []), 0))
        runtime.release(runtime.lookup_pins)

    def test_mtp_only_captures_prompt_rows_with_committed_base_state(self):
        runtime = self.make_scheduler(speculative_tokens=3)
        runtime.positions = [512, 1024]
        hashes = [b"first", b"shared"]
        requests = {
            req: Data(num_prompt_tokens=1028, block_hashes=hashes, has_encoder_inputs=False)
            for req in ("prompt", "drafts", "short")
        }
        runtime.lookup_overlap = 512
        runtime.set_request_overlap(requests["prompt"], 0)
        self.assertEqual(runtime.limit_prefill(requests["prompt"], 0, 1028), 512)
        self.assertEqual(runtime.limit_prefill(requests["prompt"], 508, 520), 520)
        runtime.lookup_overlap = 1024
        runtime.set_request_overlap(requests["prompt"], 512)
        self.assertEqual(runtime.limit_prefill(requests["prompt"], 512, 516), 516)
        output = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["prompt", "drafts", "short"],
                num_computed_tokens=[512, 512, 1020],
                resumed_req_ids=set(),
            ),
            num_scheduled_tokens={"prompt": 512, "drafts": 512, "short": 4},
            scheduled_spec_decode_tokens={"drafts": [1, 2, 3]},
        )
        plan = runtime.make_plan(output, requests)
        self.assertEqual(set(plan.captures), {"prompt"})

    def test_mtp_runner_restores_before_native_copy_after_scheduler_output_deepcopy(self):
        order = []

        class Runner:
            def execute_model(self, scheduler_output):
                copied = deepcopy(scheduler_output)
                self._prepare_inputs(copied, [512])
                order.append("native align copy")
                self.execute_model_state = object()

            def _prepare_inputs(self, scheduler_output, scheduled_tokens):
                order.append("input prep")

            def sample_tokens(self):
                order.append("native sample")

        runtime = self.make_scheduler(speculative_tokens=3)
        key = (0, b"shared")
        plan = CheckpointPlan(
            {"req": ((0, b"next"), 1024)}, {"req": (key, 512)}, runtime.directory, 16
        )

        def restore(copied_plan):
            self.assertIs(copied_plan.directory, plan.directory)
            self.assertEqual(copied_plan.restores, plan.restores)
            order.append("restore")

        runner = Runner()

        def capture(captured_plan, scheduled_tokens, *, defer):
            self.assertTrue(defer)
            runner._sparse_pc_worker.capture_directory = plan.directory
            order.append("capture")

        def finish_captures():
            runner._sparse_pc_worker.capture_directory = None
            order.append("publish")

        runner._sparse_pc_worker = Data(
            restore=restore,
            capture=capture,
            capture_directory=None,
            finish_captures=finish_captures,
        )
        with patch.dict(
            modules, {"vllm_ascend.worker.model_runner_v1": Data(NPUModelRunner=Runner)}
        ):
            _patch_model_runner()
        runner.execute_model(Data(sparse_pc_plan=plan, num_scheduled_tokens={"req": 512}))
        runner.sample_tokens()
        self.assertEqual(
            order, ["input prep", "restore", "native align copy", "capture", "native sample", "publish"],
        )

    def test_mtp_does_not_publish_a_corrected_optimistic_boundary(self):
        worker = fake_capture_worker(16, 0, 8)
        worker.runner = Data(requests={"req": Data(num_computed_tokens=509)})
        key = (0, b"prefix")
        plan = CheckpointPlan({"req": (key, 1024)}, {}, None, 16)
        with patch("vllm_ascend_sparse_pc.runtime.capture_checkpoint_state") as copy:
            worker.capture(plan, {"req": 512})
            copy.assert_not_called()
        self.assertIsNone(worker.cache.get(key))

    def test_worker_waits_for_pinned_copies_before_publishing(self):
        runtime = self.make_scheduler()
        key = (0, b"prefix")
        other_key = (0, b"other prefix")
        evicted_key = (0, b"old prefix")
        worker = fake_capture_worker(16, 0, 8)
        worker.cache.put(evicted_key, snapshot(512, 8))
        runtime.directory.workers[evicted_key] = 1
        worker.pinned_copies = True
        worker.runner = Data(
            requests={req: Data(num_computed_tokens=0) for req in ("req", "other")},
            mamba_state_idx={"req": 0, "other": 0},
            device="npu:0",
        )
        worker.state_blocks = lambda req_id, position: [({}, [2], 0), ({}, [3], 0)]
        plan = CheckpointPlan(
            {"req": (key, 512), "other": (other_key, 512)}, {}, runtime.directory, 16,
        )
        order = []

        def synchronize():
            self.assertNotIn(key, runtime.directory.workers)
            self.assertNotIn(other_key, runtime.directory.workers)
            order.append("wait")

        def capture(_caches, _block_ids, _index, _copy_funcs, *, device, pinned):
            self.assertTrue(pinned)
            self.assertEqual(device, "cpu")
            order.append("copy")
            return {len(order): Tensor(4)}, {}

        event = Data(record=lambda stream: order.append("record"), synchronize=synchronize)
        fake_torch = Data(npu=Data(Event=lambda: event, current_stream=lambda device: object()))
        with (
            patch.dict(modules, {"torch": fake_torch}),
            patch("vllm_ascend_sparse_pc.runtime.capture_checkpoint_state", side_effect=capture),
        ):
            worker.capture(plan, {"req": 512, "other": 512}, defer=True)
            self.assertNotIn(key, runtime.directory.workers)
            self.assertNotIn(evicted_key, runtime.directory.workers)
            self.assertEqual(worker.capture_batch_bytes, 16)
            self.assertEqual(worker.cache.gdn_used, 0)
            worker.finish_captures()
        self.assertEqual(order, ["copy", "copy", "copy", "copy", "record", "wait"])
        self.assertEqual(dict(runtime.directory.workers), {key: 1, other_key: 1})
        self.assertEqual(worker.cache.gdn_used, 16)

    def test_worker_skips_device_copy_when_only_shared_checkpoints_would_fit(self):
        runtime = self.make_scheduler()
        worker = fake_capture_worker(16, 0, 8)
        worker.cache.put("warm", snapshot(512, 12), shared=True)
        worker.cache.put("cold", snapshot(512, 4))
        worker.runner = Data(requests={"req": Data(num_computed_tokens=0)})
        plan = CheckpointPlan({"req": ((0, b"candidate"), 512)}, {}, runtime.directory, 16)
        with patch("vllm_ascend_sparse_pc.runtime.capture_checkpoint_state") as copy:
            worker.capture(plan, {"req": 512})
            copy.assert_not_called()
        self.assertEqual(worker.captured_bytes, 0)
        self.assertEqual(list(worker.cache.entries), ["warm", "cold"])

    def test_mtp_restore_resets_acceptance_only_for_restored_row(self):
        position = 512
        key = (0, b"prefix")
        worker = SparseCacheWorker.__new__(SparseCacheWorker)
        worker.cache = SparsePrefixCache(16)
        worker.cache.put(key, snapshot(position, 16))
        worker.runner = Data(
            requests={
                "restored": Data(num_computed_tokens=position),
                "native": Data(num_computed_tokens=position),
            },
            input_batch=Data(
                num_accepted_tokens_cpu=[2, 4, 3],
                req_id_to_index={"decoding": 0, "restored": 1, "native": 2},
            ),
        )
        worker.copy_funcs = None
        worker.pinned_copies = True
        worker.state_blocks = lambda req_id, pos: [({}, [12], 0)]
        plan = CheckpointPlan(
            {}, {"restored": (key, position)}, None, 16, native_restores={"native": position},
        )
        with patch("vllm_ascend_sparse_pc.runtime.restore_checkpoint_state") as copy:
            worker.restore(plan)
            copy.assert_called_once_with(
                worker.cache.get(key).checkpoints[position], {}, [12], 0, None,
                non_blocking=True,
            )
        self.assertEqual(worker.runner.input_batch.num_accepted_tokens_cpu, [2, 1, 1])

    def test_native_captures_preserve_all_aligned_prompt_chunks_and_cpu_persists_shared(self):
        runtime = self.make_scheduler(speculative_tokens=3)
        runtime.alignment = runtime.interval = runtime.coordinator.hash_block_size = 768
        hashes = [str(i).encode() for i in range(60)]
        null = Data(is_null=True, block_id=0)
        blocks = [null] * 60
        blocks[20] = Data(is_null=False, block_id=101, block_hash=None)
        blocks[41] = Data(is_null=False, block_id=102, block_hash=None)
        blocks[51] = Data(is_null=False, block_id=103, block_hash=None)
        pool = Data(
            get_cached_block=lambda key, group_ids: None,
            cache_full_blocks=lambda *args, **kwargs: None,
            null_block=null,
        )
        runtime.coordinator.block_pool = pool
        runtime.native_managers = (Data(
            kv_cache_group_id=1, block_size=768, block_pool=pool,
            req_to_blocks={"req": blocks},
        ),)
        request = Data(
            num_prompt_tokens=45000, block_hashes=hashes, has_encoder_inputs=False, num_preemptions=0,
        )
        runtime.set_request_overlap(request, 0)
        output = Data(
            scheduled_new_reqs=[Data(req_id="req", num_computed_tokens=0)],
            scheduled_cached_reqs=Data(req_ids=[], num_computed_tokens=[], resumed_req_ids=set()),
            num_scheduled_tokens={"req": 16128},
            scheduled_spec_decode_tokens={},
        )
        plan1 = runtime.make_plan(output, {"req": request})
        self.assertEqual(plan1.native_captures["req"].position, 16128)
        self.assertEqual(plan1.captures, {})

        # Second native chunk must also register a native checkpoint (matching native align).
        output2 = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[16128], resumed_req_ids=set(),
            ),
            num_scheduled_tokens={"req": 16128},
            scheduled_spec_decode_tokens={},
        )
        plan2 = runtime.make_plan(output2, {"req": request})
        self.assertEqual(plan2.native_captures["req"].position, 32256)
        self.assertEqual(plan2.captures, {})

        # An observed overlap target persists to CPU (shared) and also registers native HBM.
        runtime.lookup_overlap = 39936
        runtime.set_request_overlap(request, 32256)
        tokens3 = runtime.limit_prefill(request, 32256, 12744)
        self.assertEqual(tokens3, 7680)
        output3 = Data(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=Data(
                req_ids=["req"], num_computed_tokens=[32256], resumed_req_ids=set(),
            ),
            num_scheduled_tokens={"req": tokens3},
            scheduled_spec_decode_tokens={},
        )
        plan3 = runtime.make_plan(output3, {"req": request})
        self.assertEqual(plan3.captures["req"][1], 39936)
        self.assertIn(plan3.captures["req"][0], plan3.shared_captures)
        self.assertEqual(plan3.native_captures["req"].position, 39936)

    def test_async_scheduling_polls_copy_stream_without_blocking_sample_tokens(self):
        runtime = self.make_scheduler()
        key = (0, b"async-prefix")
        worker = fake_capture_worker(16, 0, 8)
        worker.pinned_copies = True
        worker.runner = Data(
            requests={"req": Data(num_computed_tokens=0)},
            mamba_state_idx={"req": 0},
            device="npu:0",
            use_async_scheduling=True,
        )
        worker.state_blocks = lambda req_id, position: [({}, [2], 0)]
        plan = CheckpointPlan({"req": (key, 512)}, {}, runtime.directory, 16, step_id=1)

        events = []
        ready = {"capture": False}

        class FakeEvent:
            def __init__(self):
                self.synced = False
                self.stream_name = None
                events.append(self)

            def record(self, stream):
                self.stream_name = stream.name

            def query(self):
                return ready["capture"]

            def synchronize(self):
                self.synced = True

        class FakeStream:
            def __init__(self, device=None, name="copy"):
                self.name = name
                self.waited = []

            def wait_event(self, ev):
                self.waited.append(ev)

        class StreamCtx:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self.stream

            def __exit__(self, *args):
                return False

        compute_stream = FakeStream(name="compute")
        fake_torch = Data(
            npu=Data(
                Event=FakeEvent,
                Stream=lambda device=None: FakeStream(device=device, name="copy"),
                stream=StreamCtx,
                current_stream=lambda device: compute_stream,
            )
        )

        class Runner:
            use_async_scheduling = True

            def __init__(self):
                self._sparse_pc_worker = worker
                self.execute_model_state = None

            def execute_model(self, scheduler_output):
                self.execute_model_state = object()
                return None

            def _prepare_inputs(self, scheduler_output, scheduled_tokens):
                return None

            def sample_tokens(self):
                return "async-output"

        with (
            patch.dict(modules, {
                "torch": fake_torch,
                "vllm_ascend.worker.model_runner_v1": Data(NPUModelRunner=Runner),
            }),
            patch(
                "vllm_ascend_sparse_pc.runtime.capture_checkpoint_state",
                return_value=({0: Tensor(8)}, {}),
            ),
        ):
            _patch_model_runner()
            runner = Runner()
            runner.execute_model(Data(sparse_pc_plan=plan, num_scheduled_tokens={"req": 512}))
            # Copy ran on dedicated copy stream waiting on forward_event.
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0].stream_name, "compute")
            self.assertEqual(events[1].stream_name, "copy")
            self.assertEqual(worker.copy_stream.waited, [events[0]])
            # sample_tokens must NOT block when capture is still running.
            self.assertEqual(runner.sample_tokens(), "async-output")
            self.assertFalse(events[1].synced)
            self.assertEqual(worker.copy_wait_seconds, 0.0)
            self.assertNotIn(key, runtime.directory.workers)
            # Next execute_model adds a device-side wait_event (zero host sync).
            runner.execute_model(Data(sparse_pc_plan=None, num_scheduled_tokens={}))
            self.assertEqual(compute_stream.waited, [events[1]])
            self.assertFalse(events[1].synced)
            # Once DMA completes, polling publishes immediately without synchronize().
            ready["capture"] = True
            self.assertEqual(runner.sample_tokens(), "async-output")
            self.assertFalse(events[1].synced)
            self.assertEqual(runtime.directory.workers[key], 1)
            self.assertEqual(worker.cache.gdn_used, 8)

    def test_tp_workers_coordinate_evictions_despite_concurrent_pin_release(self):
        runtime = self.make_scheduler()
        directory = runtime.directory
        k1, k2, k3 = (0, b"k1"), (0, b"k2"), (0, b"k3")
        workers = [fake_capture_worker(16, rank, 8) for rank in range(2)]
        for w in workers:
            w.cache.put(k1, snapshot(512, 8))
            w.cache.put(k2, snapshot(512, 8))
            w.runner = Data(
                requests={"req": Data(num_computed_tokens=0)},
                mamba_state_idx={"req": 0},
            )
            w.state_blocks = lambda req_id, position: [({}, [2], 0)]
        directory.workers[k1] = runtime.all_workers
        directory.workers[k2] = runtime.all_workers
        # k1 is pinned when rank 0 runs, then unpinned before rank 1 runs!
        directory.pins[k1] = 1
        plan = CheckpointPlan({"req": (k3, 512)}, {}, directory, 16, step_id=7)
        with patch(
            "vllm_ascend_sparse_pc.runtime.capture_checkpoint_state",
            return_value=({0: Tensor(8)}, {}),
        ):
            workers[0].capture(plan, {"req": 512})
            # Simulate concurrent scheduler update_from_output releasing k1.
            del directory.pins[k1]
            workers[1].capture(plan, {"req": 512})
        # Both ranks must evict k2 and retain (k1, k3) with no zombie keys.
        self.assertEqual(list(workers[0].cache.entries), [k1, k3])
        self.assertEqual(list(workers[1].cache.entries), [k1, k3])
        self.assertEqual(dict(directory.workers), {k1: runtime.all_workers, k3: runtime.all_workers})
        runtime.finish_captures(plan)
        self.assertEqual(dict(directory.evictions), {})

    def test_dp_selects_highest_empirical_mass_position_with_large_budget(self):
        with patch.dict(environ, {
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY": "hist_exp_decay",
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_NUM_CHECKPOINTS": "8",
            "VLLM_ASCEND_SPARSE_PREFIX_CACHE_LAPLACE_ALPHA": "1.0",
        }):
            runtime = self.make_scheduler(speculative_tokens=3)
        runtime.coordinator.max_model_len = 16384
        runtime.tracker = type(runtime.tracker)(
            max_len=16384, budget=8, mode="exp_decay", bin_size=512, alpha=1.0,
        )
        for _ in range(50):
            runtime.tracker.observe(3072)
        runtime.tracker.solve()
        request = Data(
            num_prompt_tokens=4096, block_hashes=[str(i).encode() for i in range(8)],
            has_encoder_inputs=False,
        )
        runtime.set_request_overlap(request, 0)
        # Despite M=8 Laplace checkpoints, the proactive split targets the 3072 mode.
        self.assertEqual(request._sparse_pc_dp_target, 3072)
        self.assertEqual(runtime.limit_prefill(request, 0, 4096), 3072)

    def test_pinned_buffer_recycling_and_finish_captures_pin_protection(self):
        class PinnedTensor(Tensor):
            def is_pinned(self):
                return True

        runtime = self.make_scheduler()
        directory = runtime.directory
        old_key, new_key = (0, b"old"), (0, b"new")
        old_ckpt = RecurrentCheckpoint(512, {0: PinnedTensor(8)}, {})
        worker = fake_capture_worker(8, 0, 8)
        worker.pinned_copies = True
        worker.cache.put(old_key, PrefixCheckpointStore({512: old_ckpt}))
        directory.workers[old_key] = 1
        worker.runner = Data(
            requests={"req": Data(num_computed_tokens=0)},
            mamba_state_idx={"req": 0},
            device="npu:0",
        )
        worker.state_blocks = lambda req_id, position: [({}, [2], 0)]
        plan = CheckpointPlan({"req": (new_key, 512)}, {}, directory, 8, step_id=1)

        seen_reuse = []

        def fake_capture(_caches, _block_ids, _index, _copy_funcs, *, device, pinned, reuse=None):
            seen_reuse.append(reuse)
            return {0: PinnedTensor(8)}, {}

        event = Data(record=lambda stream: None, query=lambda: True, synchronize=lambda: None)
        fake_torch = Data(npu=Data(Event=lambda: event, current_stream=lambda device: object()))
        with (
            patch.dict(modules, {"torch": fake_torch}),
            patch("vllm_ascend_sparse_pc.runtime.capture_checkpoint_state", side_effect=fake_capture),
        ):
            worker.capture(plan, {"req": 512}, defer=False)
        self.assertEqual(seen_reuse, [old_ckpt])
        self.assertEqual(worker.free_buffers, [])
        self.assertEqual(dict(directory.workers), {new_key: 1})

        # Verify finish_captures protects pinned entries if put() would otherwise evict.
        extra_key = (0, b"extra")
        directory.pins[new_key] = 1
        worker.inflight_captures.append(
            Data(
                step_id=2,
                directory=directory,
                items=[(extra_key, RecurrentCheckpoint(512, {0: PinnedTensor(8)}, {}), False)],
                total_bytes=8,
                event=None,
            )
        )
        worker.inflight_bytes = 8
        worker.inflight_keys.add(extra_key)
        worker.finish_captures(blocking=True)
        self.assertIsNotNone(worker.cache.get(new_key))
        self.assertIsNone(worker.cache.get(extra_key))
        self.assertEqual(len(worker.free_buffers), 1)
