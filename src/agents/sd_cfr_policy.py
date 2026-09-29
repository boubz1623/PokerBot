"""Trajectory-sampled Single Deep CFR policy for heads-up Hold'em."""

import json
from pathlib import Path
import random

from src.agents.advantage_network import AdvantageModel
from src.rl import holdem_encoding


def write_manifest(path: Path, *, iterations: int,
                   negative_regret_fallback: str) -> None:
    """Reference the seat strategies that were actually sampled in each round."""
    if iterations < 1 or negative_regret_fallback not in ("uniform", "argmax"):
        raise ValueError("Invalid Single Deep CFR manifest")
    path = Path(path)
    paths = {str(seat): [f"iteration_models/seat{seat}_iter{iteration:04d}.pt"
                         for iteration in range(1, iterations + 1)]
             for seat in (0, 1)}
    for files in paths.values():
        for file in files:
            if not (path.parent / file).is_file():
                raise FileNotFoundError(path.parent / file)
    payload = {"format_version": 1, "game": "holdem",
               "encoding_version": holdem_encoding.ENCODING_VERSION,
               "iterations": iterations,
               "negative_regret_fallback": negative_regret_fallback,
               "models": paths,
               "sampling": "choose iteration with probability proportional to iteration "
                           "once per hand, separately for each acting seat"}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class SDCFRPolicy:
    """Choose one value network per hand and keep it throughout that hand."""

    def __init__(self, models: dict[int, list[AdvantageModel]], *,
                 negative_regret_fallback: str, seed: int = 0):
        if (negative_regret_fallback not in ("uniform", "argmax") or
                set(models) != {0, 1} or not models[0] or
                len(models[0]) != len(models[1])):
            raise ValueError("Invalid Single Deep CFR models")
        self.models = models
        self.iterations = len(models[0])
        self.negative_regret_fallback = negative_regret_fallback
        self._rng = random.Random(seed)
        self._active_seat = None
        self._active_model = None

    @classmethod
    def load(cls, path: Path, *, seed: int = 0) -> "SDCFRPolicy":
        path = Path(path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved.get("format_version") != 1 or saved.get("game") != "holdem" or
                saved.get("encoding_version") != holdem_encoding.ENCODING_VERSION or
                saved.get("iterations", 0) < 1 or
                set(saved.get("models", {})) != {"0", "1"}):
            raise ValueError("Unsupported Single Deep CFR manifest")
        count = saved["iterations"]
        if any(len(saved["models"][str(seat)]) != count for seat in (0, 1)):
            raise ValueError("Incomplete Single Deep CFR manifest")
        models = {seat: [AdvantageModel.load(path.parent / filename)
                         for filename in saved["models"][str(seat)]]
                  for seat in (0, 1)}
        if any(model.config.game != "holdem" for seat in (0, 1)
               for model in models[seat]):
            raise ValueError("Single Deep CFR needs Hold'em advantage models")
        return cls(models,
                   negative_regret_fallback=saved["negative_regret_fallback"],
                   seed=seed)

    def start_hand(self, seat: int) -> None:
        if seat not in (0, 1):
            raise ValueError("Seat must be 0 or 1")
        iteration = self._rng.choices(range(self.iterations),
                                      weights=range(1, self.iterations + 1))[0]
        self._active_seat = seat
        self._active_model = self.models[seat][iteration]

    def act(self, observation):
        if observation.player != self._active_seat or self._active_model is None:
            raise RuntimeError("Call start_hand(seat) before acting")
        actions = observation.legal_actions
        if not actions:
            raise ValueError("Expected an active decision")
        state = holdem_encoding.encode(observation)[None, :]
        values = self._active_model.predict_batch(state)[0]
        regrets = [float(values[int(action)]) for action in actions]
        positives = [max(0.0, value) for value in regrets]
        total = sum(positives)
        if total:
            probabilities = [value / total for value in positives]
        elif self.negative_regret_fallback == "argmax":
            best = max(regrets)
            count = sum(value == best for value in regrets)
            probabilities = [1.0 / count if value == best else 0.0
                             for value in regrets]
        else:
            probabilities = [1.0 / len(actions)] * len(actions)
        threshold = self._rng.random()
        cumulative = 0.0
        for action, probability in zip(actions, probabilities):
            cumulative += probability
            if threshold < cumulative:
                return action
        return actions[-1]
