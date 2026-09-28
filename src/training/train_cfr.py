"""Full-tree tabular CFR for Kuhn Poker, with simultaneous regret updates."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents.cfr_agent import CFRAgent, information_sets
from src.agents.dqn_agent import DQNAgent
from src.agents.equilibrium_agent import EquilibriumAgent
from src.env.kuhn_poker import Card, KuhnPoker, LEGAL_ACTIONS
from src.evaluation.equilibrium_benchmark import (
    exact_against_equilibrium, exact_against_random, exact_match_mixed,
    exact_expected_payoff, worst_case_against_policy,
)
from src.evaluation.kuhn_exact import DEALS, HISTORIES_BY_SEAT


def write_strategy_comparison(agent: CFRAgent, reference: EquilibriumAgent,
                              dqn: DQNAgent | None, path: Path):
    """Compare action probabilities in each of the 12 information sets."""
    lines = ["# CFR strategy after training", "",
             "The listed action is BET before a wager or CALL when facing one. "
             "The other legal action receives the remaining probability. "
             "The reference is the published Kuhn equilibrium with gamma = 1/2; "
             "the DQN column is its deterministic greedy choice.", "",
             "| Seat | Card | History | Listed action | Published P | CFR P | DQN choice |",
             "| ---: | --- | --- | --- | ---: | ---: | --- |"]
    for seat in (0, 1):
        for history in HISTORIES_BY_SEAT[seat]:
            for card in Card:
                other = next(candidate for candidate in Card if candidate != card)
                env = KuhnPoker()
                env.reset(cards=(card, other) if seat == 0 else (other, card))
                for action in history:
                    env.step(action)
                observation = env.observe(seat)
                active = observation.legal_actions[1]
                p_reference = float(reference.action_probabilities(observation)[active])
                p_cfr = float(agent.action_probabilities(observation)[active])
                dqn_action = dqn.act(observation).name.lower() if dqn else "—"
                label = "-".join(action.name.lower() for action in history) or "start"
                lines.append(f"| {seat} | {card.name.title()} | {label} | {active.name.lower()} | "
                             f"{p_reference:.3f} | {p_cfr:.3f} | {dqn_action} |")
    lines.extend(["", "Source: [Hoehn et al. (2005)](https://poker.cs.ualberta.ca/publications/AAAI05.pdf) "
                  "and [OpenSpiel's optimal Kuhn policy](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/kuhn_poker/kuhn_poker.cc).", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


class CFRTrainer:
    """Regret matching at each private-card/public-history information set.

    A full iteration visits all six deals and all terminal paths. It computes
    both players' regret deltas using one frozen current policy, then applies
    them together. The average policy weights by the acting player's reach.
    """

    def __init__(self):
        self.regret_sum = {key: [0.0, 0.0] for key in information_sets()}
        self.strategy_sum = {key: [0.0, 0.0] for key in information_sets()}
        self.iterations = 0
        self._terminal_values = {}
        for cards in DEALS:
            # Cache rewards once; the game environment remains the rule source.
            def collect(history):
                env = KuhnPoker()
                env.reset(cards=cards)
                for action in history:
                    env.step(action)
                if env.terminal:
                    self._terminal_values[(cards, history)] = env.rewards[0]
                else:
                    for action in env.legal_actions:
                        collect(history + (action,))
            collect(())

    @staticmethod
    def regret_match(regrets: list[float]) -> tuple[float, float]:
        positives = [max(0.0, regret) for regret in regrets]
        total = sum(positives)
        if total == 0:
            return (0.5, 0.5)
        return (positives[0] / total, positives[1] / total)

    def current_strategy(self) -> dict:
        return {key: self.regret_match(regrets)
                for key, regrets in self.regret_sum.items()}

    def average_agent(self) -> CFRAgent:
        probabilities = {}
        for key, sums in self.strategy_sum.items():
            total = sum(sums)
            probabilities[key] = sums[0] / total if total else 0.5
        return CFRAgent(probabilities)

    def step(self):
        policy = self.current_strategy()
        regret_delta = {key: [0.0, 0.0] for key in policy}
        strategy_delta = {key: [0.0, 0.0] for key in policy}

        def visit(cards, history, reach0, reach1):
            if history not in LEGAL_ACTIONS:
                return self._terminal_values[(cards, history)]
            # Lengths 0 and 2 are player 0's decision points; length 1 is 1's.
            seat = 0 if len(history) in (0, 2) else 1
            key = (seat, cards[seat], history)
            probabilities = policy[key]
            actions = LEGAL_ACTIONS[history]
            action_values = [visit(cards, history + (action,),
                                   reach0 * probability if seat == 0 else reach0,
                                   reach1 * probability if seat == 1 else reach1)
                             for action, probability in zip(actions, probabilities)]
            value = sum(probability * action_value
                        for probability, action_value in zip(probabilities, action_values))
            opponent_reach = reach1 if seat == 0 else reach0
            own_reach = reach0 if seat == 0 else reach1
            sign = 1 if seat == 0 else -1
            for index in (0, 1):
                regret_delta[key][index] += opponent_reach * sign * (action_values[index] - value) / 6
                strategy_delta[key][index] += own_reach * probabilities[index] / 6
            return value

        for cards in DEALS:
            visit(cards, (), 1.0, 1.0)
        for key in policy:
            for index in (0, 1):
                self.regret_sum[key][index] += regret_delta[key][index]
                self.strategy_sum[key][index] += strategy_delta[key][index]
        self.iterations += 1


def train(iterations: int = 20_000, eval_every: int = 2_000,
          output: Path = Path("results/cfr"),
          checkpoint_dir: Path = Path("checkpoints/cfr"),
          dqn_checkpoint: Path | None = Path("checkpoints/self_play_seed43/agent_10000.pt")) -> dict:
    if iterations < 1 or eval_every < 1:
        raise ValueError("iterations and eval_every must be positive")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer = CFRTrainer()
    reference = EquilibriumAgent()
    dqn = DQNAgent.load(dqn_checkpoint) if dqn_checkpoint and dqn_checkpoint.is_file() else None
    rows = []

    def record():
        agent = trainer.average_agent()
        worst = worst_case_against_policy(agent)
        against_reference = exact_against_equilibrium(agent, reference)
        against_random = exact_against_random(agent)
        profile_value = exact_expected_payoff(agent, agent)
        # The game value is (-1/18, +1/18); averaging the two deviations
        # gives the usual two-player zero-sum exploitability.
        exploitability = -sum(worst["by_seat"]) / 2
        row = {"iterations": trainer.iterations,
               "profile_value_seat0": float(profile_value),
               "worst_case": worst, "exploitability": exploitability,
               "vs_equilibrium": against_reference, "vs_random": against_random}
        if dqn:
            row["vs_selected_dqn"] = exact_match_mixed(agent, dqn)
        rows.append(row)
        agent.save(checkpoint_dir / f"agent_{trainer.iterations}.json",
                   iterations=trainer.iterations)
        (output / "metrics.json").write_text(
            json.dumps({"settings": {"iterations": iterations, "eval_every": eval_every,
                                     "dqn_checkpoint": str(dqn_checkpoint) if dqn else None},
                        "metrics": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"iterations={trainer.iterations:6d} exploitability={exploitability:.6f} "
              f"profile_value={float(profile_value):+.6f}", flush=True)

    record()
    for _ in range(iterations):
        trainer.step()
        if trainer.iterations % eval_every == 0 or trainer.iterations == iterations:
            record()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([row["iterations"] for row in rows], [row["exploitability"] for row in rows], marker="o")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(xlabel="CFR iterations", ylabel="Exploitability (chips/hand)",
           title="Kuhn Poker: average CFR strategy")
    fig.tight_layout()
    fig.savefig(output / "exploitability.png", dpi=150)
    plt.close(fig)
    write_strategy_comparison(trainer.average_agent(), reference, dqn,
                              output / "strategy_comparison.md")
    return {"metrics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--output", type=Path, default=Path("results/cfr"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/cfr"))
    parser.add_argument("--dqn-checkpoint", type=Path,
                        default=Path("checkpoints/self_play_seed43/agent_10000.pt"))
    args = parser.parse_args()
    train(args.iterations, args.eval_every, args.output, args.checkpoint_dir,
          args.dqn_checkpoint)


if __name__ == "__main__":
    main()
