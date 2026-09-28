"""Reservoir memory for external-sampling CFR training examples."""

import random

import numpy as np

from src.training.train_mccfr import TraversalSample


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

    def sample(self, batch_size: int, *, with_iterations: bool = False):
        if not 1 <= batch_size <= len(self.items):
            raise ValueError("Invalid batch size")
        batch = self._rng.sample(self.items, batch_size)
        result = (np.stack([item.state for item in batch]),
                  np.stack([item.legal_mask for item in batch]),
                  np.stack([item.targets for item in batch]))
        if with_iterations:
            return (*result, np.asarray([item.iteration for item in batch],
                                        dtype=np.float32))
        return result
