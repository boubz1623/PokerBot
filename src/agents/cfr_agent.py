"""A saved tabular mixed strategy learned by CFR, with no neural network."""

from fractions import Fraction
import json
from pathlib import Path
import random

from src.env.kuhn_poker import Action, Card, Observation
from src.evaluation.kuhn_exact import HISTORIES_BY_SEAT


InfoSet = tuple[int, Card, tuple[Action, ...]]


def information_sets() -> tuple[InfoSet, ...]:
    return tuple((seat, card, history) for seat in (0, 1)
                 for card in Card for history in HISTORIES_BY_SEAT[seat])


class CFRAgent:
    """Store first-action probabilities; second action gets the complement."""

    def __init__(self, first_action_probability: dict[InfoSet, float], seed: int = 0):
        if set(first_action_probability) != set(information_sets()):
            raise ValueError("CFR policy needs all 12 Kuhn information sets")
        if any(not 0 <= value <= 1 for value in first_action_probability.values()):
            raise ValueError("Action probabilities must be in [0, 1]")
        self.first_action_probability = dict(first_action_probability)
        self._rng = random.Random(seed)

    def action_probabilities(self, observation: Observation) -> dict[Action, Fraction]:
        if not observation.legal_actions:
            raise ValueError("Expected an active decision observation")
        key = (observation.player, observation.card, observation.history)
        first = Fraction(str(self.first_action_probability[key]))
        a0, a1 = observation.legal_actions
        return {a0: first, a1: 1 - first}

    def act(self, observation: Observation) -> Action:
        distribution = self.action_probabilities(observation)
        a0, a1 = observation.legal_actions
        return a0 if self._rng.random() < float(distribution[a0]) else a1

    def save(self, path: str | Path, *, iterations: int):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"seat": seat, "card": card.name.lower(),
                 "history": [action.name.lower() for action in history],
                 "first_action_probability": self.first_action_probability[(seat, card, history)]}
                for seat, card, history in information_sets()]
        path.write_text(json.dumps({"format_version": 1, "iterations": iterations,
                                    "strategy": rows}, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "CFRAgent":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format_version"] != 1:
            raise ValueError("Unsupported CFR checkpoint format")
        strategy = {(row["seat"], Card[row["card"].upper()],
                     tuple(Action[name.upper()] for name in row["history"])):
                    row["first_action_probability"] for row in data["strategy"]}
        return cls(strategy, seed)
