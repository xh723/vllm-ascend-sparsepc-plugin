# vllm-ascend-sparse-pc

Sparse Prefix Caching for Hybrid and Recurrent LLM Serving — a monkey-patch
plugin for [vllm-ascend](https://github.com/vllm-project/vllm-ascend).

This package is a self-contained port of the placement algorithm from
*Sparse Prefix Caching for Hybrid and Recurrent LLM Serving* (arXiv:2605.05219)
and its reference implementation. It caches GatedDeltaNet (GDN) recurrent state
at a sparse set of DP-optimal checkpoint positions instead of every block,
shrinking the recurrent-state footprint so more sequences fit in the prefix
cache.

The plugin patches vllm-ascend **at runtime** — it does not require any source
changes to vllm-ascend.

## Requirements

- A **pristine** vllm-ascend 0.23.0 — i.e. one that does **not** already
  contain the sparse-prefix-cache code. If you have a development branch with
  that code in-tree, revert/remove it first; otherwise the patches here would
  double-apply.
- vllm (the matching version vllm-ascend builds against).
- A hybrid (full-attention + GDN linear-attention) model such as the Qwen3.8 /
  Qwen3.5 GDN family.
- Enable vLLM prefix caching with Mamba cache mode `align`. The plugin supports
  the V1 model runner, single-node tensor parallelism, and Qwen MTP
  (`qwen3_5_mtp`, normalized to `mtp` by vLLM) with matching GDN
  speculative state slots. Engines using other speculative methods, pipeline
  or context parallelism, or a KV/encoder transfer connector use native
  prefix caching.

## Install

```bash
pip install -e .
```

This installs the `vllm_ascend_sparse_pc` package (and registers the algorithm
modules). The monkey-patches are applied the first time the package is
imported.

## Activate

`pip install -e .` registers a `vllm.general_plugins` entry point
(`ascend_sparse_pc = vllm_ascend_sparse_pc:register`). vllm loads general
plugins when it starts, so the monkey-patches are applied automatically in the
engine-core and worker processes — no launcher code change and no explicit
import are required.

Two things are required for the patch to actually take effect:

1. The master switch must be on (the plugin reads its own env vars):

   ```bash
   export VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED=1
   export VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY=fixed_interval
   ```

2. The plugin must be installed into the same Python environment vllm runs
   from (`pip install -e .`).

For a manual import (e.g. in a script that then starts vllm), importing the
package applies the patches directly:

```python
import vllm_ascend_sparse_pc  # noqa: F401  applies the monkey-patches
```

`apply()` is idempotent and safe to call repeatedly.

### Verify it took effect

Confirm the entry point is registered:

```bash
python -c "import importlib.metadata as m; print([e.value for e in m.entry_points(group='vllm.general_plugins') if 'sparse' in e.name])"
```

At runtime, the engine log shows the actual token alignment, checkpoint
interval, per-worker CPU budget, and speculative token count. For a Qwen MTP
configuration with three draft tokens, look for `Sparse prefix cache enabled`
with `speculative_tokens=3`. If the engine uses native prefix caching while
the plugin is enabled, look for `Sparse prefix cache is inactive` and its
reason. These messages use vLLM's logger and are visible at
`VLLM_LOGGING_LEVEL=INFO`. With `STRATEGY=hist_exp_decay`, the engine logs each
new placement after warmup and at the configured replan cadence.

## Configuration

All configuration is via environment variables (read from `os.environ` by the
plugin's own `envs` module, mirroring vllm-ascend's names):

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_ENABLED` | `0` | master switch |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_STRATEGY` | `fixed_interval` | `fixed_interval` or `hist_exp_decay` with additional DP-selected native checkpoints |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_CHECKPOINT_INTERVAL` | `256` | minimum checkpoint spacing and minimum extra prefix reuse for a split, rounded up to the shared KV alignment |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_KERNEL_BLOCK_SIZE` | `16` | alignment for the standalone placement helper |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_BIN_SIZE` | `16` | histogram bin size in tokens, combined with the shared KV alignment |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_NUM_CHECKPOINTS` | `16` | DP checkpoint budget `M` |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_WARMUP_REQUESTS` | `100` | new-request admissions before the first DP solve |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_GAMMA` | `0.99` | exp-decay drift factor |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_REPLAN_INTERVAL` | `100` | re-solve cadence |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_LAPLACE_ALPHA` | `1.0` | total Laplace pseudo-count mass |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_BUDGET_GB` | `1.0` | retained CPU checkpoint budget in GiB per worker. A zero budget selects native caching |
| `VLLM_ASCEND_SPARSE_PREFIX_CACHE_RECOMPUTE_ATTN_WEIGHT` | `0.0` | attention-aware recompute cost |

## Monkey-patch design

Both strategies retain native GDN checkpoints at eligible aligned prompt
prefill boundaries (spaced by at least `CHECKPOINT_INTERVAL`) in the vLLM
block pool while keeping decode-phase and unselected MTP slots out of the
Mamba prefix hash map. When attention lookup observes a deeper reusable
prefix, the scheduler can add one cut to offload the exact GDN state at that
boundary to CPU and register its native slot. Shared and reused CPU
checkpoints receive retention priority, normally within 75% of each worker's
budget.

With `hist_exp_decay`, the overlap histogram takes one sample per new
admission. During warmup, cold prefills keep native chunk boundaries without
extra cuts. Once the DP solver produces an empirical placement, each cold
prompt can add at most one proactive cut at the highest-mass DP mode and
persist that checkpoint to CPU (in addition to native HBM) so the next
matching request reuses it immediately even under HBM eviction pressure.
Setting `GAMMA=0.99` and `REPLAN_INTERVAL=10` under the plugin's environment
prefix follows the paper's update cadence and decay factor.

Native-boundary checkpoints reuse the existing recurrent and convolution
state slots in the vLLM block pool. Each TP rank verifies the completed
forward boundary and physical slot before the scheduler registers the exact
prefix hash. These checkpoints follow the block pool's eviction lifecycle.
For CPU checkpoints, workers offload pinned D2H copies on a dedicated NPU
copy stream with recycled pinned host buffers, coordinate evictions per
capture step across TP ranks, and publish non-blockingly via `event.query()`
under async scheduling instead of stalling `sample_tokens` on forward pass
completion.

For a FullAttention overlap of `P` tokens, the scheduler returns the largest
aligned position `C <= P` that every rank can restore. Native checkpoints at
`C` use vLLM's normal block references and align-mode state copy. CPU
checkpoints stay pinned until the step completes and restore through a private
Mamba source block before the same align-mode copy. FullAttention KV stays in
the vLLM block pool.

SparsePC logs lookup overlap, candidate hit tokens, admitted overlap, and
scheduled restore tokens. Lookups retried before admission can contribute
multiple times to candidate hit tokens. Use window differences of `new restore
tokens` and `new prompt tokens` to measure first-admission reuse. The scheduler
also reports native restore tokens, planned and published native checkpoints,
and the number of planned CPU captures.
Worker logs report copied bytes, copy submission time, host time waiting for
the capture event, and evictions about every 32 capture plans.

With MTP, the plugin captures committed prompt prefill state and lets native
GDN handle draft states and acceptance. FullAttention lookup applies vLLM's
MTP trailing block drop. To exercise a hit, use two prompts whose shared prefix
contains a native or observed checkpoint boundary plus one FullAttention
block, with additional tokens after that shared prefix.

## Tests

```bash
python -m pytest tests/
```

The DP solver and scheduler lifecycle tests run on CPU and use NumPy. The
scheduler lifecycle tests also run with `python -m unittest discover -s tests -p test_runtime.py`.

## License

Apache-2.0.
