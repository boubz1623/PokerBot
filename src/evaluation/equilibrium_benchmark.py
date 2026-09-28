"""Exact source-grounded equilibrium benchmark for saved Kuhn agents."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import torch

from src.agents.dqn_agent import DQNAgent
from src.agents.equilibrium_agent import EquilibriumAgent
from src.env.kuhn_poker import Action, Card, KuhnPoker, LEGAL_ACTIONS
from src.evaluation.kuhn_exact import DEALS, HISTORIES_BY_SEAT


class PurePolicy:
    def __init__(self, table: dict):
        self.table = table

    def act(self, observation):
        return self.table[(observation.card, observation.history)]


class UniformPolicy:
    """Exact uniform legal-action opponent for mixed-policy evaluation."""

    def action_probabilities(self, observation):
        return {action: Fraction(1, len(observation.legal_actions))
                for action in observation.legal_actions}


def _distribution(agent, observation) -> dict[Action, Fraction]:
    if hasattr(agent, "action_probabilities"):
        distribution = agent.action_probabilities(observation)
    else:
        distribution = {agent.act(observation): Fraction(1)}
    if (set(distribution) - set(observation.legal_actions) or
            any(probability < 0 for probability in distribution.values()) or
            sum(distribution.values()) != 1):
        raise ValueError("Invalid action distribution")
    return distribution


def exact_expected_payoff(player0, player1) -> Fraction:
    """Expected net chips for seat 0; enumerate deals and mixed actions."""
    def visit(cards, history):
        env = KuhnPoker()
        env.reset(cards=cards)
        for action in history:
            env.step(action)
        if env.terminal:
            return Fraction(env.rewards[0])
        observation = env.observe(env.current_player)
        player = player0 if env.current_player == 0 else player1
        return sum(probability * visit(cards, history + (action,))
                   for action, probability in _distribution(player, observation).items()
                   if probability)
    return sum(visit(cards, ()) for cards in DEALS) / len(DEALS)


def exact_match_mixed(agent, opponent) -> dict:
    by_seat = [exact_expected_payoff(agent, opponent),
               -exact_expected_payoff(opponent, agent)]
    report = {"by_seat": [float(value) for value in by_seat],
              "mean_reward": float(sum(by_seat) / 2)}
    if all(isinstance(value, Fraction) and value.denominator <= 1_000_000
           for value in by_seat):
        report["fractions"] = [str(value) for value in by_seat]
    return report


def exact_against_equilibrium(agent, reference: EquilibriumAgent) -> dict:
    return exact_match_mixed(agent, reference)


def exact_against_random(agent) -> dict:
    random_policy = UniformPolicy()
    by_seat = [exact_expected_payoff(agent, random_policy),
               -exact_expected_payoff(random_policy, agent)]
    return {"by_seat": [float(value) for value in by_seat],
            "mean_reward": float(sum(by_seat) / 2)}


def worst_case_against_policy(reference) -> dict:
    """Enumerate all 64 pure opponents for each seat."""
    values = []
    for reference_seat in (0, 1):
        opponent_seat = 1 - reference_seat
        keys = tuple((card, history) for card in Card
                     for history in HISTORIES_BY_SEAT[opponent_seat])
        choices = tuple(LEGAL_ACTIONS[history] for _, history in keys)
        worst = None
        for actions in product(*choices):
            opponent = PurePolicy(dict(zip(keys, actions)))
            value = (exact_expected_payoff(reference, opponent)
                     if reference_seat == 0 else
                     -exact_expected_payoff(opponent, reference))
            worst = value if worst is None else min(worst, value)
        values.append(worst)
    report = {"by_seat": [float(value) for value in values]}
    if all(isinstance(value, Fraction) and value.denominator <= 1_000_000
           for value in values):
        report["fractions"] = [str(value) for value in values]
    return report


def worst_case_against_equilibrium(reference: EquilibriumAgent) -> dict:
    """Compatibility name for the published-equilibrium verification."""
    return worst_case_against_policy(reference)


def reference_table(reference: EquilibriumAgent) -> list[dict]:
    rows = []
    for seat in (0, 1):
        for history in HISTORIES_BY_SEAT[seat]:
            for card in Card:
                other = next(candidate for candidate in Card if candidate != card)
                env = KuhnPoker()
                env.reset(cards=(card, other) if seat == 0 else (other, card))
                for action in history:
                    env.step(action)
                distribution = reference.action_probabilities(env.observe(seat))
                rows.append({"seat": seat, "card": card.name.lower(),
                             "history": "-".join(a.name.lower() for a in history) or "start",
                             "action_probabilities": {a.name.lower(): str(p)
                                                      for a, p in distribution.items()}})
    return rows


def benchmark(checkpoints: dict[str, Path], gamma: Fraction = Fraction(1, 2)) -> dict:
    reference = EquilibriumAgent(gamma)
    reference_value = exact_expected_payoff(reference, reference)
    worst = worst_case_against_equilibrium(reference)
    return {
        "sources": [
            "https://poker.cs.ualberta.ca/publications/AAAI05.pdf",
            "https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/kuhn_poker/kuhn_poker.cc",
        ],
        "gamma": str(reference.gamma),
        "reference_strategy": reference_table(reference),
        "reference_value_for_seat_0": {"fraction": str(reference_value),
                                       "decimal": float(reference_value)},
        "reference_worst_case": worst,
        "checkpoints": {name: {"path": str(path),
                               "vs_equilibrium": exact_against_equilibrium(
                                   DQNAgent.load(path), reference)}
                        for name, path in checkpoints.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/dqn_seed42/agent_30000.pt"))
    parser.add_argument("--selected", type=Path,
                        default=Path("checkpoints/self_play_seed43/agent_10000.pt"))
    parser.add_argument("--final", type=Path,
                        default=Path("checkpoints/self_play_seed43/agent_30000.pt"))
    parser.add_argument("--gamma", type=Fraction, default=Fraction(1, 2))
    parser.add_argument("--output", type=Path,
                        default=Path("results/self_play_seed43/equilibrium_benchmark.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = benchmark({"initial": args.initial, "selected": args.selected,
                        "final": args.final}, gamma=args.gamma)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reference_value": report["reference_value_for_seat_0"],
                      "reference_worst_case": report["reference_worst_case"],
                      "checkpoints": report["checkpoints"]}, indent=2))


if __name__ == "__main__":
    main()
