"""Saved tabular average CFR policy for fixed-limit Leduc."""

import json
from pathlib import Path
import random

from src.env.leduc_poker import Action, Card, Observation


class LeducCFRAgent:
    def __init__(self, policy: dict[tuple, tuple[float, ...]], seed: int = 0):
        self.policy = policy
        self._rng = random.Random(seed)

    @staticmethod
    def key(observation: Observation) -> tuple:
        return (observation.player, observation.card,
                observation.public_card, observation.history)

    def action_probabilities(self, observation: Observation) -> dict[Action, float]:
        probabilities = self.policy[self.key(observation)]
        return dict(zip(observation.legal_actions, probabilities))

    def act(self, observation: Observation) -> Action:
        threshold = self._rng.random()
        cumulative = 0.0
        for action, probability in self.action_probabilities(observation).items():
            cumulative += probability
            if threshold < cumulative:
                return action
        return observation.legal_actions[-1]

    def save(self, path: str | Path, *, iterations: int):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"seat": seat, "card": card.name,
                 "public_card": public.name if public is not None else None,
                 "history": [[action.name for action in round_history]
                             for round_history in history],
                 "probabilities": list(probabilities)}
                for (seat, card, public, history), probabilities in self.policy.items()]
        path.write_text(json.dumps({"format_version": 1, "iterations": iterations,
                                    "strategy": rows}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "LeducCFRAgent":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format_version"] != 1:
            raise ValueError("Unsupported Leduc CFR checkpoint")
        policy = {}
        for row in data["strategy"]:
            key = (row["seat"], Card[row["card"]],
                   Card[row["public_card"]] if row["public_card"] else None,
                   tuple(tuple(Action[name] for name in round_history)
                         for round_history in row["history"]))
            policy[key] = tuple(row["probabilities"])
        return cls(policy, seed)
