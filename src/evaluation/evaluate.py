"""Evaluate with exploration disabled, equal hands per seat, and fresh RNGs."""

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent
from src.agents.random_agent import RandomAgent
from src.env.kuhn_poker import Card, KuhnPoker


def evaluate(agent, games_per_seat: int = 10_000, seed: int = 12345) -> dict:
    if games_per_seat < 2:
        raise ValueError("At least two games per seat are required")
    rows = []
    for seat in (0, 1):
        env = KuhnPoker(seed + 10 * seat)
        opponent = RandomAgent(seed + 10 * seat + 1)
        rewards = []
        actions = Counter()
        for _ in range(games_per_seat):
            env.reset()
            while not env.terminal:
                observation = env.observe(env.current_player)
                if env.current_player == seat:
                    action = agent.act(observation)
                    actions[action.name.lower()] += 1
                else:
                    action = opponent.act(observation)
                env.step(action)
            rewards.append(env.rewards[seat])
        mean = float(np.mean(rewards))
        se = float(np.std(rewards, ddof=1) / math.sqrt(games_per_seat))
        rows.append({"seat": seat, "games": games_per_seat, "mean_reward": mean,
                     "standard_error": se, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
                     "wins": sum(r > 0 for r in rewards), "losses": sum(r < 0 for r in rewards),
                     "action_counts": dict(actions),
                     "action_frequencies": {k: v / sum(actions.values()) for k, v in actions.items()}})
    mean = sum(row["mean_reward"] for row in rows) / 2
    se = math.sqrt(sum(row["standard_error"] ** 2 for row in rows)) / 2
    return {"seed": seed, "games": 2 * games_per_seat, "by_seat": rows,
            "mean_reward": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "random_policy_baseline": 0.0}


def exact_vs_random(agent: DQNAgent) -> dict:
    """Enumerate every deal and random-opponent branch for a greedy DQN.

    This removes evaluation sampling variance; it does not measure exploitability.
    """
    values = []
    for seat in (0, 1):
        def visit(cards, history):
            env = KuhnPoker()
            env.reset(cards=cards)
            for action in history:
                env.step(action)
            if env.terminal:
                return float(env.rewards[seat])
            if env.current_player == seat:
                action = agent.act(env.observe(seat))
                return visit(cards, history + (action,))
            return sum(visit(cards, history + (a,)) for a in env.legal_actions) / len(env.legal_actions)
        values.append(sum(visit(cards, ()) for cards in itertools.permutations(Card, 2)) / 6)
    return {"by_seat": values, "mean_reward": sum(values) / 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games-per-seat", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=54321)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    agent = DQNAgent.load(args.checkpoint)
    result = evaluate(agent, args.games_per_seat, args.seed)
    result["exact_vs_random"] = exact_vs_random(agent)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
