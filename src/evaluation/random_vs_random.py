"""Run with python -m src.evaluation.random_vs_random --games 100000."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from src.agents.random_agent import RandomAgent
from src.env.kuhn_poker import KuhnPoker


def simulate(games: int = 100_000, seed: int = 42) -> dict:
    if games < 2:
        raise ValueError("Use at least two games to estimate sampling uncertainty")
    env = KuhnPoker(seed)
    agents = [RandomAgent(seed + 1), RandomAgent(seed + 2)]
    histories = Counter()
    actions = [Counter(), Counter()]
    wins = [0, 0]
    total = total_squared = total_actions = 0
    max_actions = 0
    for _ in range(games):
        env.reset()
        length = 0
        while not env.terminal:
            player = env.current_player
            observation = env.observe(player)
            action = agents[player].act(observation)
            assert action in observation.legal_actions
            actions[player][action.name.lower()] += 1
            env.step(action)
            length += 1
            assert length <= 3, "A Kuhn hand must terminate within three actions"
        r0, r1 = env.rewards
        assert r0 + r1 == 0
        assert abs(r0) in (1, 2)
        wins[0 if r0 > 0 else 1] += 1
        total += r0
        total_squared += r0 * r0
        total_actions += length
        max_actions = max(max_actions, length)
        histories['-'.join(a.name.lower() for a in env.history)] += 1
    mean = total / games
    variance = (total_squared - games * mean * mean) / (games - 1)
    margin = 1.96 * math.sqrt(variance / games)
    return {
        "games": games, "seed": seed,
        "average_net_chips": [mean, -mean],
        "player_0_approx_95_percent_ci": [mean - margin, mean + margin],
        "exact_random_policy_expected_net_chips": [0.125, -0.125],
        "wins": wins, "losses": wins[::-1],
        "action_counts_by_seat": [dict(c) for c in actions],
        "terminal_history_counts": dict(sorted(histories.items())),
        "average_actions_per_hand": total_actions / games,
        "max_actions_per_hand": max_actions,
        "zero_sum_checks_passed": games,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(simulate(args.games, args.seed), indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
