"""Uniform reservoir of best-response decisions for NFSP's average policy."""

import random

import numpy as np


class ReservoirBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._rng = random.Random(seed)
        self.items: list[tuple[np.ndarray, np.ndarray, int]] = []
        self.seen = 0

    def __len__(self) -> int:
        return len(self.items)

    def push(self, state: np.ndarray, mask: np.ndarray, action: int):
        if not mask[action]:
            raise ValueError("Reservoir action must be legal")
        self.seen += 1
        item = (state.copy(), mask.copy(), int(action))
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            index = self._rng.randrange(self.seen)
            if index < self.capacity:
                self.items[index] = item

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if batch_size < 1 or batch_size > len(self.items):
            raise ValueError("Invalid reservoir batch size")
        batch = self._rng.sample(self.items, batch_size)
        return (np.stack([row[0] for row in batch]),
                np.stack([row[1] for row in batch]),
                np.asarray([row[2] for row in batch], dtype=np.int64))
