"""Inspect every Kuhn information set for saved PyTorch checkpoints.

Run: python -m src.evaluation.strategy_report
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from src.agents.dqn_agent import DQNAgent
from src.env.kuhn_poker import Action, Card, KuhnPoker
from src.evaluation.evaluate import exact_vs_random
from src.evaluation.kuhn_exact import (
    DEALS, HISTORIES_BY_SEAT, best_response, exact_match, policy_table,
)


class TableAgent:
    """A deterministic policy used only for exact decision-flip comparisons."""

    def __init__(self, policies: dict[int, dict]):
        self.policies = policies

    def act(self, observation):
        return self.policies[observation.player][(observation.card, observation.history)]


def history_name(history: tuple[Action, ...]) -> str:
    return "-".join(action.name.lower() for action in history) or "start"


def response_table(result: dict, acting_seat: int) -> dict:
    """Best response *in* acting_seat to the agent playing the other seat."""
    raw = result["best_response_actions_by_opponent_seat"][1 - acting_seat]
    return {(card, history): Action[raw[f"{card.name.lower()}:{history_name(history)}"].upper()]
            for card in Card for history in HISTORIES_BY_SEAT[acting_seat]}


def reached_response_states(fixed_policies: dict[int, dict], responses: dict[int, dict]) -> set:
    """States seen by each best responder for at least one ordered deal."""
    reached = set()
    for response_seat in (0, 1):
        fixed_seat = 1 - response_seat
        for cards in DEALS:
            env = KuhnPoker()
            env.reset(cards=cards)
            while not env.terminal:
                seat = env.current_player
                key = (cards[seat], env.history)
                if seat == response_seat:
                    reached.add((seat, *key))
                    action = responses[seat][key]
                else:
                    action = fixed_policies[fixed_seat][key]
                env.step(action)
    return reached


def decision_observation(seat: int, card: Card,
                         history: tuple[Action, ...]):
    """Construct one observation without exposing the synthetic other card."""
    other = next(candidate for candidate in Card if candidate != card)
    env = KuhnPoker()
    env.reset(cards=(card, other) if seat == 0 else (other, card))
    for action in history:
        env.step(action)
    return env.observe(seat)


def inspect_checkpoint(path: Path) -> dict:
    agent = DQNAgent.load(path)
    fixed = {seat: policy_table(agent, seat) for seat in (0, 1)}
    best = best_response(agent)
    responses = {seat: response_table(best, seat) for seat in (0, 1)}
    reached = reached_response_states(fixed, responses)
    rows = []
    for seat in (0, 1):
        for history in HISTORIES_BY_SEAT[seat]:
            for card in Card:
                observation = decision_observation(seat, card, history)
                q_values = agent.q_values(observation)
                rows.append({
                    "seat": seat, "card": card.name.lower(),
                    "history": history_name(history),
                    "legal_actions": [action.name.lower() for action in observation.legal_actions],
                    "q_values": {action.name.lower(): float(q_values[int(action)])
                                 for action in observation.legal_actions},
                    "greedy_action": fixed[seat][(card, history)].name.lower(),
                    "best_response_action_in_this_seat": responses[seat][(card, history)].name.lower(),
                    "best_response_reaches_state": (seat, card, history) in reached,
                })
    return {"checkpoint": str(path),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "exact_vs_random": exact_vs_random(agent),
            "best_response": {"worst_case_by_seat": best["worst_case_by_seat"],
                              "mean_worst_case": best["mean_worst_case"]},
            "decisions": rows}


def build_report(checkpoints: dict[str, Path]) -> dict:
    if len(checkpoints) < 2:
        raise ValueError("Compare at least two checkpoints")
    agents = {name: DQNAgent.load(path) for name, path in checkpoints.items()}
    records = {name: inspect_checkpoint(path) for name, path in checkpoints.items()}
    first = next(iter(agents))
    for name, agent in agents.items():
        records[name]["exact_vs_first"] = exact_match(agent, agents[first])
    names = list(records)
    changes = {}
    one_change_effects = {}
    for earlier, later in zip(names, names[1:]):
        changed = []
        for before, after in zip(records[earlier]["decisions"], records[later]["decisions"]):
            assert (before["seat"], before["card"], before["history"]) == (
                after["seat"], after["card"], after["history"])
            if before["greedy_action"] != after["greedy_action"]:
                changed.append({"seat": before["seat"], "card": before["card"],
                                "history": before["history"],
                                "from": before["greedy_action"],
                                "to": after["greedy_action"]})
        changes[f"{earlier}_to_{later}"] = changed
        base = {seat: policy_table(agents[earlier], seat) for seat in (0, 1)}
        base_random = records[earlier]["exact_vs_random"]["mean_reward"]
        base_worst = records[earlier]["best_response"]["mean_worst_case"]
        effects = []
        for change in changed:
            policy = {seat: table.copy() for seat, table in base.items()}
            card = Card[change["card"].upper()]
            history = (() if change["history"] == "start" else
                       tuple(Action[name.upper()] for name in change["history"].split("-")))
            policy[change["seat"]][(card, history)] = Action[change["to"].upper()]
            variant = TableAgent(policy)
            effects.append({**change,
                            "delta_vs_random": exact_vs_random(variant)["mean_reward"] - base_random,
                            "delta_worst_case": best_response(variant)["mean_worst_case"] - base_worst})
        one_change_effects[f"{earlier}_to_{later}"] = effects
    return {"checkpoints": records, "policy_changes": changes,
            "one_change_effects": one_change_effects}


def render_markdown(report: dict) -> str:
    lines = ["# Kuhn Poker strategy report", "",
             "Each row is one information set: own card, seat, and public history. "
             "Q-values are predicted net chips for legal actions, not probabilities. "
             "The greedy action has probability 1 under evaluation.", "",
             "The best-response action is the move an opponent respecting "
             "private information would take **in this seat** against the checkpoint "
             "playing the other seat. It is a counterstrategy comparison, "
             "not a response to the action in the same row. An off-path response "
             "choice may be arbitrary among equally good choices.", "",
             "Q-value scales can differ across checkpoints; compare action rankings "
             "within a row. Exact payoffs below come from game enumeration, not "
             "from the network's Q estimates.", "",
             "## Exact payoff summary", "",
             "| Checkpoint | Vs random, seat 0 | Vs random, seat 1 | Vs random, mean | "
             "Vs first, mean | Worst, seat 0 | Worst, seat 1 | Worst, mean |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, record in report["checkpoints"].items():
        random_values = record["exact_vs_random"]["by_seat"]
        worst = record["best_response"]["worst_case_by_seat"]
        lines.append(f"| {name} | {random_values[0]:+.3f} | {random_values[1]:+.3f} | "
                     f"{record['exact_vs_random']['mean_reward']:+.3f} | "
                     f"{record['exact_vs_first']['mean_reward']:+.3f} | "
                     f"{worst[0]:+.3f} | {worst[1]:+.3f} | "
                     f"{record['best_response']['mean_worst_case']:+.3f} |")
    for name, record in report["checkpoints"].items():
        lines.extend(["", f"## {name}", "", f"Checkpoint: `{record['checkpoint']}`  ",
                      f"SHA-256: `{record['sha256']}`", ""])
        for seat in (0, 1):
            lines.extend([f"### Seat {seat}", "",
                          "| Card | Public history | Legal Q-values | Greedy | "
                          "Best response in this seat | BR state reached? |",
                          "| --- | --- | --- | --- | --- | --- |"])
            for row in record["decisions"]:
                if row["seat"] != seat:
                    continue
                q_text = ", ".join(f"{action} {value:+.3f}"
                                   for action, value in row["q_values"].items())
                lines.append(f"| {row['card'].title()} | {row['history']} | {q_text} | "
                             f"{row['greedy_action']} | "
                             f"{row['best_response_action_in_this_seat']} | "
                             f"{'yes' if row['best_response_reaches_state'] else 'no'} |")
            lines.append("")
    lines.extend(["## Changes in greedy actions", ""])
    for pair, changes in report["policy_changes"].items():
        lines.append(f"### {pair.replace('_to_', ' → ')}")
        lines.append("")
        if not changes:
            lines.append("No action changes.")
        else:
            for change in changes:
                lines.append(f"- Seat {change['seat']}, {change['card']}, "
                             f"{change['history']}: {change['from']} → {change['to']}")
        lines.append("")
    lines.extend(["## One-change experiments", "",
                  "For each row, start from the earlier checkpoint's greedy policy "
                  "and apply only that action change. These exact payoff deltas "
                  "show local effects; simultaneous changes can interact, so the "
                  "deltas need not add up to the later checkpoint's result.", "",
                  "| Comparison | Seat | Card | History | Change | Δ vs random | Δ worst case |",
                  "| --- | ---: | --- | --- | --- | ---: | ---: |"])
    for pair, effects in report["one_change_effects"].items():
        for effect in effects:
            lines.append(f"| {pair.replace('_to_', ' → ')} | {effect['seat']} | "
                         f"{effect['card']} | {effect['history']} | "
                         f"{effect['from']} → {effect['to']} | "
                         f"{effect['delta_vs_random']:+.3f} | "
                         f"{effect['delta_worst_case']:+.3f} |")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path,
                        default=Path("checkpoints/dqn_seed42/agent_30000.pt"))
    parser.add_argument("--selected", type=Path,
                        default=Path("checkpoints/self_play_seed43/agent_10000.pt"))
    parser.add_argument("--final", type=Path,
                        default=Path("checkpoints/self_play_seed43/agent_30000.pt"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/self_play_seed43/strategy_report.md"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = build_report({"initial": args.initial, "selected": args.selected,
                           "final": args.final})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(report), encoding="utf-8")
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} and {json_path}")


if __name__ == "__main__":
    main()
