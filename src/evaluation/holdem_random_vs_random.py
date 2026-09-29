"""Seeded random-agent simulation for heads-up fixed-limit Hold'em."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.agents.random_agent import RandomAgent
from src.env.holdem_poker import Action, HoldemPoker


def simulate(games: int = 10_000, seed: int = 42) -> dict:
    if games < 1:
        raise ValueError("games must be positive")
    env = HoldemPoker(seed)
    agents = [RandomAgent(seed + 1), RandomAgent(seed + 2)]
    action_counts = [Counter(), Counter()]
    terminal_counts = Counter()
    button_counts = Counter()
    total_reward = [0.0, 0.0]
    total_actions = 0
    max_actions = 0
    for _ in range(games):
        env.reset()
        button_counts[env.button] += 1
        actions_in_hand = 0
        while not env.terminal:
            player = env.current_player
            observation = env.observe(player)
            action = agents[player].act(observation)
            assert action in observation.legal_actions
            action_counts[player][action.name.lower()] += 1
            env.step(action)
            actions_in_hand += 1
            assert actions_in_hand <= 30, "A capped Hold'em hand should terminate"
        assert sum(env.rewards) == 0
        terminal_counts["fold" if env.history[-1][-1] == Action.FOLD else "showdown"] += 1
        for player in (0, 1):
            total_reward[player] += env.rewards[player]
        total_actions += actions_in_hand
        max_actions = max(max_actions, actions_in_hand)
    return {
        "games": games,
        "seed": seed,
        "button_counts": {str(seat): button_counts[seat] for seat in (0, 1)},
        "average_net_chips": [reward / games for reward in total_reward],
        "terminal_counts": dict(terminal_counts),
        "action_counts_by_seat": [dict(counts) for counts in action_counts],
        "average_actions_per_hand": total_actions / games,
        "max_actions_per_hand": max_actions,
        "zero_sum_checks_passed": games,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(simulate(args.games, args.seed), indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
