"""Full-tree tabular CFR reference for two-player fixed-limit Leduc."""

import argparse
from copy import copy
from dataclasses import dataclass
import json
from pathlib import Path

from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.env.leduc_poker import Action, LeducPoker
from src.evaluation.leduc_exact import DEALS, best_response, exact_against_random


@dataclass
class _Node:
    seat: int | None
    key: tuple | None
    reward0: float
    actions: tuple[Action, ...] = ()
    children: tuple["_Node", ...] = ()


class LeducCFRTrainer:
    def __init__(self):
        self.actions: dict[tuple, tuple[Action, ...]] = {}
        self.roots = []

        def build(env):
            if env.terminal:
                return _Node(None, None, float(env.rewards[0]))
            seat = env.current_player
            observation = env.observe(seat)
            key = LeducCFRAgent.key(observation)
            actions = observation.legal_actions
            existing = self.actions.setdefault(key, actions)
            if existing != actions:
                raise ValueError("Inconsistent Leduc information set")
            children = []
            for action in actions:
                child = copy(env)
                child.step(action)
                children.append(build(child))
            return _Node(seat, key, 0.0, actions, tuple(children))

        for cards in DEALS:
            env = LeducPoker()
            env.reset(cards=cards)
            self.roots.append(build(env))
        self.regrets = {key: [0.0] * len(actions) for key, actions in self.actions.items()}
        self.strategy_sum = {key: [0.0] * len(actions) for key, actions in self.actions.items()}
        self.iterations = 0

    @staticmethod
    def regret_match(regrets: list[float]) -> tuple[float, ...]:
        positives = [max(value, 0.0) for value in regrets]
        total = sum(positives)
        return tuple(value / total for value in positives) if total else (
            1 / len(regrets),) * len(regrets)

    def average_agent(self) -> LeducCFRAgent:
        policy = {}
        for key, sums in self.strategy_sum.items():
            total = sum(sums)
            policy[key] = tuple(value / total for value in sums) if total else (
                1 / len(sums),) * len(sums)
        return LeducCFRAgent(policy)

    def step(self):
        policy = {key: self.regret_match(values) for key, values in self.regrets.items()}
        regret_delta = {key: [0.0] * len(values) for key, values in self.regrets.items()}
        strategy_delta = {key: [0.0] * len(values) for key, values in self.regrets.items()}
        chance = 1 / len(self.roots)

        def visit(node, reach0, reach1):
            if node.seat is None:
                return node.reward0
            seat = node.seat
            probabilities = policy[node.key]
            child_values = [visit(child, reach0 * p if seat == 0 else reach0,
                                  reach1 * p if seat == 1 else reach1)
                            for child, p in zip(node.children, probabilities)]
            value = sum(p * child_value for p, child_value in zip(probabilities, child_values))
            opponent_reach = reach1 if seat == 0 else reach0
            own_reach = reach0 if seat == 0 else reach1
            sign = 1 if seat == 0 else -1
            for index, (probability, child_value) in enumerate(zip(probabilities, child_values)):
                regret_delta[node.key][index] += chance * opponent_reach * sign * (child_value - value)
                strategy_delta[node.key][index] += chance * own_reach * probability
            return value

        for root in self.roots:
            visit(root, 1.0, 1.0)
        for key in self.regrets:
            for index in range(len(self.regrets[key])):
                self.regrets[key][index] += regret_delta[key][index]
                self.strategy_sum[key][index] += strategy_delta[key][index]
        self.iterations += 1


def train(*, iterations: int = 2000, eval_every: int = 500,
          output: Path = Path("results/leduc_cfr"),
          checkpoint_dir: Path = Path("checkpoints/leduc_cfr")) -> dict:
    if iterations < 1 or eval_every < 1:
        raise ValueError("iterations and eval_every must be positive")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer = LeducCFRTrainer()
    rows = []

    def record():
        agent = trainer.average_agent()
        path = checkpoint_dir / f"agent_{trainer.iterations}.json"
        agent.save(path, iterations=trainer.iterations)
        response = best_response(agent)
        row = {"iterations": trainer.iterations,
               "information_sets": len(trainer.actions),
               "checkpoint": str(path),
               "exploitability": response["exploitability"],
               "worst_case_by_seat": response["worst_case_by_seat"],
               "vs_random": exact_against_random(agent)}
        rows.append(row)
        (output / "metrics.json").write_text(json.dumps(
            {"settings": {"iterations": iterations, "eval_every": eval_every},
             "metrics": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"iterations={trainer.iterations:5d} infosets={len(trainer.actions)} "
              f"exploitability={response['exploitability']:.5f}", flush=True)

    record()
    for _ in range(iterations):
        trainer.step()
        if trainer.iterations % eval_every == 0 or trainer.iterations == iterations:
            record()
    return {"metrics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()
    train(iterations=args.iterations, eval_every=args.eval_every)


if __name__ == "__main__":
    main()
