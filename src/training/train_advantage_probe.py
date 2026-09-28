"""Offline Deep-CFR wiring check: fit sampled regrets and average strategy.

The neural models do not control traversals yet. Exact exploitability compares
the learned average-policy model with tabular MCCFR after the same traversals.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.agents.advantage_network import AdvantageConfig, AdvantageModel
from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.agents.neural_policy import NeuralPolicy, PolicyConfig
from src.rl.traversal_buffer import TraversalReservoir
from src.training.train_mccfr import ExternalSamplingMCCFR, TraversalSample, exploitability


class CachedNeuralPolicy:
    """Memoize network predictions per visible information set for exact search."""

    def __init__(self, policy: NeuralPolicy, game: str):
        self.policy = policy
        self.game = game
        self.cache = {}

    def action_probabilities(self, observation):
        key = ((observation.player, observation.card, observation.history)
               if self.game == "kuhn" else LeducCFRAgent.key(observation))
        if key not in self.cache:
            self.cache[key] = self.policy.action_probabilities(observation)
        return self.cache[key]


def masked_mse(model: AdvantageModel, memory: TraversalReservoir) -> tuple[float, float] | None:
    if not memory.items:
        return None
    states = np.stack([item.state for item in memory.items])
    masks = np.stack([item.legal_mask for item in memory.items])
    targets = np.stack([item.targets for item in memory.items])
    predicted = model.predict_batch(states)
    selected = masks.astype(np.float32)
    mse = float(np.mean(np.sum((predicted - targets) ** 2 * selected, axis=1) /
                        selected.sum(axis=1)))
    zero_mse = float(np.mean(np.sum(targets ** 2 * selected, axis=1) /
                             selected.sum(axis=1)))
    return mse, zero_mse


def strategy_cross_entropy(policy: NeuralPolicy, memory: TraversalReservoir) -> float | None:
    if not memory.items:
        return None
    states = np.stack([item.state for item in memory.items])
    masks = np.stack([item.legal_mask for item in memory.items])
    targets = np.stack([item.targets for item in memory.items])
    with torch.no_grad():
        logits = policy.network(torch.from_numpy(states)).masked_fill(
            ~torch.from_numpy(masks), -torch.inf)
        logs = F.log_softmax(logits, dim=1).masked_fill(~torch.from_numpy(masks), 0)
        return float(-(torch.from_numpy(targets) * logs).sum(dim=1).mean().item())


def aggregated_strategy_batch(memory: TraversalReservoir):
    """Average reservoir targets per infoset to inspect representation error."""
    grouped = {}
    for item in memory.items:
        if item.key not in grouped:
            grouped[item.key] = [item.state, item.legal_mask,
                                 np.zeros_like(item.targets, dtype=np.float64), 0]
        grouped[item.key][2] += item.targets
        grouped[item.key][3] += 1
    states = np.stack([row[0] for row in grouped.values()])
    masks = np.stack([row[1] for row in grouped.values()])
    targets = np.stack([(row[2] / row[3]).astype(np.float32)
                        for row in grouped.values()])
    return states, masks, targets


def write_report(report: dict, path: Path):
    game = report["settings"]["game"]
    tabular = report["tabular_average"]
    neural = report["neural_average"]
    lines = [f"# {game.title()} sampled advantage probe", "",
             "Tabular MCCFR chose the actions for every traversal. The neural "
             "models were fitted afterward from sampled records; this is an "
             "offline representation check, not end-to-end Deep CFR.", "",
             f"Both policies use **{report['settings']['iterations']:,} MCCFR iterations** "
             f"and {report['decision_visits']:,} sampled decision visits. Neural "
             f"fitting took {report['fitting_seconds']:.2f} additional seconds.", "",
             "| Exact exploitability (lower is better) | Tabular average | Neural average |",
             "| --- | ---: | ---: |",
             f"| Chips/hand | {tabular['exploitability']:.6f} | "
             f"{neural['exploitability']:.6f} |", "",
             f"Mean / maximum legal-action probability error: "
             f"{neural['mean_action_probability_error']:.6f} / "
             f"{neural['max_action_probability_error']:.6f} across "
             f"{neural['evaluated_information_sets']} evaluated information sets.",
             f"The policy fit used {neural['fit_information_sets']} information "
             f"sets from its bounded reservoir; "
             f"{neural['unvisited_tabular_information_sets']} tabular information "
             "sets were never reached.", "",
             "| Advantage model | Held-out MSE | Zero-prediction MSE |",
             "| --- | ---: | ---: |"]
    for seat, values in report["advantage_models"].items():
        lines.append(f"| Seat {seat} | {values['validation_mse']:.6f} | "
                     f"{values['validation_zero_predictor_mse']:.6f} |")
    lines.extend(["", "Validation uses every tenth MCCFR iteration. Strategy "
                  "samples are averaged per observed information set before fitting, "
                  "and observed sets are weighted equally. This differs from the "
                  "online average-policy training in the Deep CFR paper. "
                  "The results are from one seed and do not establish neural "
                  "self-play convergence.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def train_probe(*, game: str = "kuhn", iterations: int = 10_000,
                steps: int = 1_000, batch_size: int = 128,
                reservoir_capacity: int = 100_000, seed: int = 42,
                output: Path | None = None,
                checkpoint_dir: Path | None = None) -> dict:
    if game not in ("kuhn", "leduc"):
        raise ValueError("game must be kuhn or leduc")
    if iterations < 10 or steps < 1 or batch_size < 1 or reservoir_capacity < 1:
        raise ValueError("Invalid training settings")
    output = Path(output or f"results/{game}_advantage_probe_seed{seed}")
    checkpoint_dir = Path(checkpoint_dir or f"checkpoints/{game}_advantage_probe_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    trainer = ExternalSamplingMCCFR(game, seed)
    advantages = {seat: TraversalReservoir(reservoir_capacity, seed + 10 + seat)
                  for seat in (0, 1)}
    advantage_validation = {seat: TraversalReservoir(max(1, reservoir_capacity // 10),
                                                      seed + 20 + seat)
                            for seat in (0, 1)}
    strategy = TraversalReservoir(reservoir_capacity, seed + 30)
    strategy_validation = TraversalReservoir(max(1, reservoir_capacity // 10), seed + 31)

    def collect(sample: TraversalSample):
        held_out = sample.iteration % 10 == 0
        if sample.kind == "advantage":
            (advantage_validation if held_out else advantages)[sample.seat].push(sample)
        else:
            (strategy_validation if held_out else strategy).push(sample)

    start = perf_counter()
    for _ in range(iterations):
        trainer.step(on_sample=collect)
    traversal_seconds = perf_counter() - start
    if not all(len(advantages[seat]) for seat in (0, 1)) or not len(strategy):
        raise ValueError("Too few samples; increase iterations")
    tabular = trainer.average_agent()
    tabular_checkpoint = checkpoint_dir / "tabular_average.json"
    tabular.save(tabular_checkpoint, iterations=iterations)
    tabular_exploitability = exploitability(game, tabular)

    models = {seat: AdvantageModel(AdvantageConfig(game=game), seed + 100 + seat)
              for seat in (0, 1)}
    policy = NeuralPolicy(PolicyConfig(game=game, hidden_size=64), seed + 200)
    policy_states, policy_masks, policy_targets = aggregated_strategy_batch(strategy)
    advantage_loss = {0: None, 1: None}
    policy_loss = None
    start = perf_counter()
    for _ in range(steps):
        for seat in (0, 1):
            states, masks, targets = advantages[seat].sample(
                min(batch_size, len(advantages[seat])))
            advantage_loss[seat] = models[seat].learn(states, masks, targets)
        policy_loss = policy.learn(policy_states, policy_masks,
                                   policy_targets.argmax(axis=1), policy_targets)
    fitting_seconds = perf_counter() - start
    for seat, model in models.items():
        model.save(checkpoint_dir / f"advantage_seat{seat}.pt")
    policy_checkpoint = checkpoint_dir / "average_policy.pt"
    policy.save(policy_checkpoint, hands=iterations)

    cached = CachedNeuralPolicy(policy, game)
    neural_exploitability = exploitability(game, cached)
    errors = []
    for key, distribution in cached.cache.items():
        actions = trainer.actions[key]
        if game == "kuhn":
            probability = tabular.first_action_probability[key]
            expected = (probability, 1 - probability)
        else:
            expected = tabular.policy[key]
        errors.extend(abs(float(distribution[action]) - target)
                      for action, target in zip(actions, expected))
    advantage_metrics = {}
    for seat in (0, 1):
        validation = masked_mse(models[seat], advantage_validation[seat])
        advantage_metrics[str(seat)] = {
            "train_samples_seen": advantages[seat].seen,
            "train_samples_stored": len(advantages[seat]),
            "validation_samples": len(advantage_validation[seat]),
            "final_batch_mse": advantage_loss[seat],
            "validation_mse": validation[0] if validation else None,
            "validation_zero_predictor_mse": validation[1] if validation else None,
            "checkpoint": str(checkpoint_dir / f"advantage_seat{seat}.pt")}
    report = {"settings": {"game": game, "iterations": iterations, "steps": steps,
                           "batch_size": batch_size, "reservoir_capacity": reservoir_capacity,
                           "seed": seed, "validation": "every tenth MCCFR iteration",
                           "strategy_fit": "uniform over infosets, reservoir targets averaged per infoset"},
              "traversal_seconds": traversal_seconds,
              "fitting_seconds": fitting_seconds,
              "decision_visits": trainer.decision_visits,
              "tabular_average": {"exploitability": tabular_exploitability,
                                  "checkpoint": str(tabular_checkpoint)},
              "neural_average": {"exploitability": neural_exploitability,
                                 "mean_action_probability_error": float(np.mean(errors)),
                                 "max_action_probability_error": max(errors),
                                 "evaluated_information_sets": len(cached.cache),
                                 "unvisited_tabular_information_sets": sum(
                                     not any(values) for values in trainer.strategy_sum.values()),
                                 "train_samples_seen": strategy.seen,
                                 "train_samples_stored": len(strategy),
                                 "fit_information_sets": len(policy_states),
                                 "validation_samples": len(strategy_validation),
                                 "final_batch_cross_entropy": policy_loss,
                                 "validation_cross_entropy": strategy_cross_entropy(
                                     policy, strategy_validation),
                                 "checkpoint": str(policy_checkpoint)},
              "advantage_models": advantage_metrics}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    write_report(report, output / "report.md")
    print(f"game={game} iterations={iterations} tabular={tabular_exploitability:.6f} "
          f"neural={neural_exploitability:.6f} "
          f"mean_policy_error={report['neural_average']['mean_action_probability_error']:.6f}",
          flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=("kuhn", "leduc"), default="kuhn")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reservoir-capacity", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    train_probe(game=args.game, iterations=args.iterations, steps=args.steps,
                batch_size=args.batch_size, reservoir_capacity=args.reservoir_capacity,
                seed=args.seed, output=args.output, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
