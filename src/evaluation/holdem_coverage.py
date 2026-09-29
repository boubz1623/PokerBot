"""Diagnose how sampled Hold'em Deep CFR training data is distributed across
betting streets and aggression depth (bet/raise actions already in the hand).

This decodes the state vectors already stored in a trainer's saved advantage
and strategy reservoirs; it runs no new environment traversals. It exists to
turn "preflop and facing-aggression data are probably sparse" into counted
numbers instead of a guess.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.rl import holdem_encoding
from src.training.train_holdem_deep_cfr import HoldemDeepCFRTrainer

ACTION_BET = 1
ACTION_RAISE = 4
_BUCKETS = ("0", "1", "2", "3+")


def _bucket(count: int) -> str:
    return str(count) if count < 3 else "3+"


def _street_and_aggression(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    streets = states[:, holdem_encoding.ROUND_OFFSET:
                     holdem_encoding.ROUND_OFFSET + holdem_encoding.ROUND_COUNT].argmax(axis=1)
    per_street = states[:, 220:].reshape(
        len(states), 4, holdem_encoding.MAX_ACTIONS_PER_STREET, holdem_encoding.ACTION_SIZE)
    per_street_raises = (per_street[:, :, :, ACTION_BET] +
                         per_street[:, :, :, ACTION_RAISE]).sum(axis=2)
    cumulative_raises = per_street_raises.sum(axis=1)
    current_street_raises = per_street_raises[np.arange(len(states)), streets]
    return streets, cumulative_raises.astype(int), current_street_raises.astype(int)


def _bucketed_counts(streets: np.ndarray, counts: np.ndarray) -> dict:
    buckets = np.array([_bucket(count) for count in counts])
    return {
        "by_aggression_bucket": {name: int((buckets == name).sum()) for name in _BUCKETS},
        "by_street_and_aggression": {
            str(street): {name: int(((buckets == name) & (streets == street)).sum())
                         for name in _BUCKETS}
            for street in range(4)},
    }


def _summarize(states: np.ndarray) -> dict:
    if len(states) == 0:
        return {"samples": 0, "by_street": {},
                "cumulative_hand_raises": {}, "current_street_raises": {}}
    streets, cumulative_raises, current_street_raises = _street_and_aggression(states)
    return {
        "samples": int(len(states)),
        "by_street": {str(street): int((streets == street).sum()) for street in range(4)},
        # Total bet/raise actions anywhere earlier in the hand (confounded by street).
        "cumulative_hand_raises": _bucketed_counts(streets, cumulative_raises),
        # Bet/raise actions within the current street only -- the more direct
        # test of "does training data cover facing a raise war this round".
        "current_street_raises": _bucketed_counts(streets, current_street_raises),
    }


def _stack_states(items) -> np.ndarray:
    if not items:
        return np.empty((0, holdem_encoding.STATE_SIZE), dtype=np.float32)
    return np.stack([item.state for item in items])


def analyze(path: Path) -> dict:
    trainer, _ = HoldemDeepCFRTrainer.load_training_state(path)
    result = {"checkpoint": str(path), "iterations": trainer.iterations,
              "traversals_per_player": trainer.traversals_per_player}
    for seat in (0, 1):
        result[f"advantage_seat{seat}"] = _summarize(_stack_states(trainer.advantages[seat].items))
        result[f"advantage_probe_seat{seat}"] = _summarize(
            _stack_states(trainer.advantage_probes[seat].items))
    result["strategy_memory"] = _summarize(_stack_states(trainer.strategy_memory.items))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path,
                        help="One or more trainer_latest.pt training-state checkpoints")
    parser.add_argument("--output", type=Path,
                        default=Path("results/holdem_coverage.json"))
    args = parser.parse_args()
    results = [analyze(path) for path in args.checkpoints]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
