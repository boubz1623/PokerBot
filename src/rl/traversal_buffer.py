"""Reservoir memory for external-sampling CFR training examples."""

import random
from typing import Callable, Hashable

import numpy as np

from src.training.train_mccfr import TraversalSample


def _stratified_batch(rng: random.Random, items: list[TraversalSample],
                      batch_size: int,
                      key: Callable[[TraversalSample], Hashable]) -> list[TraversalSample]:
    """Draw `batch_size` items without replacement, split as evenly as
    possible across the groups `key` assigns items to.

    Undersized groups contribute every item they have; the shortfall is
    redistributed (via water-filling) across the remaining groups so the
    returned batch always has exactly `batch_size` items.
    """
    buckets: dict[Hashable, list[TraversalSample]] = {}
    for item in items:
        buckets.setdefault(key(item), []).append(item)
    remaining_keys = sorted(buckets, key=str)
    remaining_batch = batch_size
    batch: list[TraversalSample] = []
    targets: dict[Hashable, int] = {}
    while remaining_keys:
        base, extra = divmod(remaining_batch, len(remaining_keys))
        targets = {bucket_key: base + (1 if index < extra else 0)
                  for index, bucket_key in enumerate(remaining_keys)}
        saturated = [bucket_key for bucket_key in remaining_keys
                    if len(buckets[bucket_key]) <= targets[bucket_key]]
        if not saturated:
            break
        for bucket_key in saturated:
            batch.extend(buckets[bucket_key])
            remaining_batch -= len(buckets[bucket_key])
            remaining_keys.remove(bucket_key)
    for bucket_key in remaining_keys:
        batch.extend(rng.sample(buckets[bucket_key], targets[bucket_key]))
    return batch


class TraversalReservoir:
    def __init__(self, capacity: int, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.seen = 0
        self.items: list[TraversalSample] = []
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def push(self, sample: TraversalSample):
        if sample.kind not in ("advantage", "strategy"):
            raise ValueError("Unknown traversal sample kind")
        if (sample.state.ndim != 1 or sample.legal_mask.ndim != 1 or
                sample.targets.shape != sample.legal_mask.shape or
                not sample.legal_mask.any() or
                not np.isfinite(sample.targets).all() or
                np.any(sample.targets[~sample.legal_mask] != 0)):
            raise ValueError("Invalid traversal sample")
        if sample.kind == "strategy" and (np.any(sample.targets < 0) or
                                           not np.isclose(sample.targets.sum(), 1)):
            raise ValueError("Invalid strategy distribution")
        stored = TraversalSample(sample.kind, sample.game, sample.iteration,
                                 sample.seat, sample.key, sample.state.copy(),
                                 sample.legal_mask.copy(), sample.targets.copy())
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(stored)
        else:
            index = self._rng.randrange(self.seen)
            if index < self.capacity:
                self.items[index] = stored

    def sample(self, batch_size: int, *, with_iterations: bool = False,
              stratify_key: Callable[[TraversalSample], Hashable] | None = None):
        if not 1 <= batch_size <= len(self.items):
            raise ValueError("Invalid batch size")
        batch = (self._rng.sample(self.items, batch_size) if stratify_key is None else
                 _stratified_batch(self._rng, self.items, batch_size, stratify_key))
        result = (np.stack([item.state for item in batch]),
                  np.stack([item.legal_mask for item in batch]),
                  np.stack([item.targets for item in batch]))
        if with_iterations:
            return (*result, np.asarray([item.iteration for item in batch],
                                        dtype=np.float32))
        return result
