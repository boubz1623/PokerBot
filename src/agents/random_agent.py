import random

from src.env.kuhn_poker import Action, Observation


class RandomAgent:
    """Uniformly sample legal actions using an independent seeded RNG."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def act(self, observation: Observation) -> Action:
        if not observation.legal_actions:
            raise ValueError("Agent must receive an active decision observation")
        return self._rng.choice(observation.legal_actions)
