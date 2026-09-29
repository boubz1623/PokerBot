"""Seeded external-sampling MCCFR for Kuhn and fixed-limit Leduc poker.

Each iteration makes one traversal per player. Chance and the other player's
actions are sampled; the traverser's actions are all expanded. Average-policy
counts use simple sampling at the non-traverser's information sets.
"""

import argparse
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Callable

import numpy as np

from src.agents.cfr_agent import CFRAgent, information_sets
from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.env.kuhn_poker import KuhnPoker, LEGAL_ACTIONS
from src.env.leduc_poker import LeducPoker
from src.evaluation.kuhn_exact import DEALS as KUHN_DEALS
from src.evaluation.leduc_exact import DEALS as LEDUC_DEALS, best_response
from src.evaluation.equilibrium_benchmark import worst_case_against_policy
from src.training.train_leduc_cfr import LeducCFRTrainer
from src.rl import encoding, leduc_encoding, holdem_encoding


@dataclass(frozen=True)
class TraversalSample:
    """Visible information and action-aligned targets from one sampled node."""

    kind: str  # 'advantage' for traverser, 'strategy' for opponent
    game: str
    iteration: int
    seat: int
    key: tuple
    state: np.ndarray
    legal_mask: np.ndarray
    targets: np.ndarray


def make_traversal_sample(kind, game, iteration, observation, key, actions, values):
    encoder = {"kuhn": encoding, "leduc": leduc_encoding,
               "holdem": holdem_encoding}[game]
    targets = np.zeros(encoder.ACTION_SIZE, dtype=np.float32)
    for action, value in zip(actions, values):
        targets[int(action)] = value
    return TraversalSample(kind, game, iteration, observation.player, key,
                           encoder.encode(observation),
                           encoder.legal_mask(observation), targets)


class ExternalSamplingMCCFR:
    """Two-player tabular external-sampling MCCFR with frozen iteration policy."""

    def __init__(self, game: str = "kuhn", seed: int = 42):
        if game not in ("kuhn", "leduc"):
            raise ValueError("game must be 'kuhn' or 'leduc'")
        self.game = game
        self.seed = seed
        self._rng = random.Random(seed)
        if game == "kuhn":
            self.actions = {key: LEGAL_ACTIONS[key[2]] for key in information_sets()}
            self.deals = KUHN_DEALS
            self.environment = KuhnPoker
        else:
            # Enumerate information sets once so unvisited states have a
            # legal uniform policy and checkpoint/evaluation remain complete.
            self.actions = LeducCFRTrainer().actions
            self.deals = LEDUC_DEALS
            self.environment = LeducPoker
        self.regrets = {key: [0.0] * len(actions)
                        for key, actions in self.actions.items()}
        self.strategy_sum = {key: [0.0] * len(actions)
                             for key, actions in self.actions.items()}
        self.iterations = 0
        self.decision_visits = 0

    @staticmethod
    def regret_match(values: list[float]) -> tuple[float, ...]:
        positives = [max(0.0, value) for value in values]
        total = sum(positives)
        return (tuple(value / total for value in positives) if total else
                (1.0 / len(values),) * len(values))

    def current_strategy(self) -> dict:
        return {key: self.regret_match(values) for key, values in self.regrets.items()}

    def average_agent(self) -> CFRAgent | LeducCFRAgent:
        policy = {}
        for key, values in self.strategy_sum.items():
            total = sum(values)
            policy[key] = (tuple(value / total for value in values) if total else
                           (1.0 / len(values),) * len(values))
        if self.game == "kuhn":
            return CFRAgent({key: probabilities[0] for key, probabilities in policy.items()})
        return LeducCFRAgent(policy)

    def _key(self, observation):
        if self.game == "kuhn":
            return (observation.player, observation.card, observation.history)
        return LeducCFRAgent.key(observation)

    def _sample_action(self, probabilities: tuple[float, ...]) -> int:
        threshold = self._rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if threshold < cumulative:
                return index
        return len(probabilities) - 1

    def step(self, on_sample: Callable[[TraversalSample], None] | None = None):
        policy = self.current_strategy()
        regret_delta = {}
        strategy_delta = {}

        def emit(kind, observation, key, actions, values):
            if on_sample is None:
                return
            on_sample(make_traversal_sample(kind, self.game, self.iterations + 1,
                                            observation, key, actions, values))

        def add(delta, key, values):
            if key not in delta:
                delta[key] = [0.0] * len(self.actions[key])
            for index, value in enumerate(values):
                delta[key][index] += value

        def visit(env, traverser):
            if env.terminal:
                return float(env.rewards[traverser])
            self.decision_visits += 1
            seat = env.current_player
            observation = env.observe(seat)
            key = self._key(observation)
            actions = self.actions[key]
            assert actions == observation.legal_actions
            probabilities = policy[key]
            if seat == traverser:
                values = []
                for action in actions:
                    child = copy(env)
                    child.step(action)
                    values.append(visit(child, traverser))
                expected = sum(p * value for p, value in zip(probabilities, values))
                advantages = tuple(value - expected for value in values)
                add(regret_delta, key, advantages)
                emit("advantage", observation, key, actions, advantages)
                return expected
            # The sampled own actions in the other player's traversal supply
            # the reach weighting for the simple-sampling average strategy.
            add(strategy_delta, key, probabilities)
            emit("strategy", observation, key, actions, probabilities)
            env.step(actions[self._sample_action(probabilities)])
            return visit(env, traverser)

        for traverser in (0, 1):
            env = self.environment()
            env.reset(cards=self._rng.choice(self.deals))
            visit(env, traverser)
        for key, values in regret_delta.items():
            for index, value in enumerate(values):
                self.regrets[key][index] += value
        for key, values in strategy_delta.items():
            for index, value in enumerate(values):
                self.strategy_sum[key][index] += value
        self.iterations += 1


def exploitability(game: str, agent) -> float:
    if game == "kuhn":
        return -sum(worst_case_against_policy(agent)["by_seat"]) / 2
    return best_response(agent)["exploitability"]


def train(*, game: str = "kuhn", iterations: int = 20_000,
          eval_every: int = 2_000, seed: int = 42,
          output: Path | None = None, checkpoint_dir: Path | None = None) -> dict:
    if iterations < 1 or eval_every < 1:
        raise ValueError("iterations and eval_every must be positive")
    output = Path(output or f"results/{game}_mccfr_seed{seed}")
    checkpoint_dir = Path(checkpoint_dir or f"checkpoints/{game}_mccfr_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer = ExternalSamplingMCCFR(game, seed)
    rows = []

    def record():
        agent = trainer.average_agent()
        checkpoint = checkpoint_dir / f"agent_{trainer.iterations}.json"
        agent.save(checkpoint, iterations=trainer.iterations)
        row = {"iterations": trainer.iterations,
               "decision_visits": trainer.decision_visits,
               "information_sets": len(trainer.actions),
               "exploitability": exploitability(game, agent),
               "checkpoint": str(checkpoint)}
        rows.append(row)
        (output / "metrics.json").write_text(json.dumps(
            {"settings": {"game": game, "iterations": iterations,
                          "eval_every": eval_every, "seed": seed,
                          "averaging": "simple_sampling"},
             "metrics": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"game={game} iterations={trainer.iterations:6d} "
              f"exploitability={row['exploitability']:.6f}", flush=True)

    record()
    for _ in range(iterations):
        trainer.step()
        if trainer.iterations % eval_every == 0 or trainer.iterations == iterations:
            record()
    return {"metrics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=("kuhn", "leduc"), default="kuhn")
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    train(game=args.game, iterations=args.iterations, eval_every=args.eval_every,
          seed=args.seed, output=args.output, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
