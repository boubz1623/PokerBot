from collections import deque
from dataclasses import dataclass
import random

import numpy as np


@dataclass(frozen=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_legal_mask: np.ndarray


class ReplayBuffer:
    """Keep recent decisions and sample them without replacement."""

    def __init__(self, capacity: int = 10_000, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._items = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def push(self, transition: Transition):
        # Own copies so later caller changes cannot corrupt past experience.
        self._items.append(Transition(
            transition.state.copy(), transition.action, transition.reward,
            transition.next_state.copy(), transition.done,
            transition.next_legal_mask.copy()))

    def sample(self, size: int) -> list[Transition]:
        return self._rng.sample(list(self._items), size)

    def __len__(self) -> int:
        return len(self._items)
