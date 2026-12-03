#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Budgeted cache for sparse recurrent-state checkpoints.

Attention KV is cached by vLLM's native block pool; this store only accounts
for the GDN recurrent-state bytes, which is the budget that sparse checkpoint
placement is trying to shrink.
"""

from collections import OrderedDict
from collections.abc import Collection, Hashable, Iterable
from itertools import chain

from vllm_ascend_sparse_pc.checkpoint import (
    PrefixCheckpointStore,
)


def _truncate_gdn(
    store: PrefixCheckpointStore, gdn_budget: int
) -> PrefixCheckpointStore:
    """Drop checkpoints (smallest position first) until GDN fits the budget."""
    gdn_size = store.gdn_bytes()
    if gdn_size <= gdn_budget:
        return store
    for pos in sorted(store.checkpoints.keys()):
        ckpt = store.checkpoints.pop(pos)
        gdn_size -= ckpt.num_bytes()
        if gdn_size <= gdn_budget:
            return store
    return store  # all checkpoints removed


class SparsePrefixCache:
    """Budgeted checkpoint cache with optional retention for reused prefixes.

    Entries are keyed by an opaque hashable prefix identity. Lookup returns
    the nearest checkpoint at or before ``seq_len``.

    Not thread-safe: it is meant to be driven by the single-threaded scheduler
    loop, matching the reference implementation.
    """

    def __init__(self, gdn_budget_bytes: int) -> None:
        self.gdn_budget = gdn_budget_bytes
        self.gdn_used = 0
        self.entries: OrderedDict[Hashable, tuple[PrefixCheckpointStore, int]] = (
            OrderedDict()
        )
        self.reused: OrderedDict[Hashable, int] = OrderedDict()
        self.reused_bytes = 0

    def mark_reused(self, key: Hashable) -> None:
        """Refresh a shared checkpoint, leaving budget for new prefixes."""
        size = self.entries[key][1]
        if key in self.reused:
            self.reused.move_to_end(key)
            return
        self.reused[key] = size
        self.reused_bytes += size
        reuse_budget = max(size, self.gdn_budget * 3 // 4)
        while self.reused_bytes > reuse_budget:
            _, demoted_size = self.reused.popitem(last=False)
            self.reused_bytes -= demoted_size

    def _evictions(
        self, key: Hashable, size: int, protected: Collection[Hashable],
        shared: bool,
    ) -> list[Hashable] | None:
        if size <= 0 or size > self.gdn_budget or key in protected:
            return None
        previous_bytes = self.entries[key][1] if key in self.entries else 0
        needed = self.gdn_used - previous_bytes + size - self.gdn_budget
        if needed <= 0:
            return []
        candidates = (key for key in self.entries if key not in self.reused)
        if shared:
            candidates = chain(candidates, self.reused)
        evicted = []
        for candidate in candidates:
            if candidate == key or candidate in protected:
                continue
            evicted.append(candidate)
            needed -= self.entries[candidate][1]
            if needed <= 0:
                return evicted
        return None

    def can_admit(
        self, key: Hashable, size: int, protected: Collection[Hashable], *, shared: bool,
    ) -> bool:
        return self._evictions(key, size, protected, shared) is not None

    def evict_keys(self, keys: Iterable[Hashable]) -> list[PrefixCheckpointStore]:
        """Evict a predetermined list of keys and return their removed stores."""
        removed: list[PrefixCheckpointStore] = []
        for candidate in keys:
            entry = self.entries.pop(candidate, None)
            if entry is None:
                continue
            store, size = entry
            self.gdn_used -= size
            self.reused_bytes -= self.reused.pop(candidate, 0)
            removed.append(store)
        return removed

    def pop_room(
        self, key: Hashable, size: int, protected: Collection[Hashable], *, shared: bool,
    ) -> list[tuple[Hashable, PrefixCheckpointStore]] | None:
        """Evict entries to fit an incoming allocation and return removed stores."""
        evicted = self._evictions(key, size, protected, shared)
        if evicted is None:
            return None
        removed: list[tuple[Hashable, PrefixCheckpointStore]] = []
        for candidate in evicted:
            store, entry_size = self.entries.pop(candidate)
            self.gdn_used -= entry_size
            self.reused_bytes -= self.reused.pop(candidate, 0)
            removed.append((candidate, store))
        return removed

    def make_room(
        self, key: Hashable, size: int, protected: Collection[Hashable], *, shared: bool,
    ) -> list[Hashable] | None:
        """Evict entries to fit an incoming allocation, or leave the cache intact."""
        removed = self.pop_room(key, size, protected, shared=shared)
        if removed is None:
            return None
        return [candidate for candidate, _ in removed]

    def put(
        self,
        key: Hashable,
        store: PrefixCheckpointStore,
        protected: Collection[Hashable] = (),
        *,
        shared: bool = False,
    ) -> list[Hashable]:
        """Insert a store and report evictions. Protected entries stay live."""
        _truncate_gdn(store, self.gdn_budget)
        gdn_b = store.gdn_bytes()
        evicted = self.make_room(key, gdn_b, protected, shared=shared)
        if evicted is None:
            return []
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.gdn_used -= previous[1]
            self.reused_bytes -= self.reused.pop(key, 0)
        self.entries[key] = (store, gdn_b)
        self.gdn_used += gdn_b
        if shared:
            self.mark_reused(key)
        return evicted

    def get(self, key: Hashable) -> PrefixCheckpointStore | None:
        entry = self.entries.get(key)
        return entry[0] if entry is not None else None

    def best_checkpoint(self, key: Hashable, seq_len: int):
        store = self.get(key)
        return store.best_checkpoint(seq_len) if store is not None else None

    @property
    def n_entries(self) -> int:
        return len(self.entries)

    def stats(self) -> dict[str, object]:
        return {
            "type": "SparsePrefixCache",
            "n_entries": self.n_entries,
            "gdn_budget_bytes": self.gdn_budget,
            "gdn_used_bytes": self.gdn_used,
        }
