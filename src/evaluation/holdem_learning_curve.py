"""Multi-seed Hold'em Deep CFR learning curves and held-out evaluation."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

from src.agents.neural_policy import NeuralPolicy
from src.evaluation.holdem_benchmark import benchmark
from src.training.train_holdem_deep_cfr import train, _write_json


def _robust_validation_score(row: dict) -> float:
    results = row["validation"]["results"]
    opponents = [name for name in results if name != "random"]
    return min(results[name]["net_chips_per_hand"] for name in opponents)


def _plot_curve(rows: list[dict], output: Path) -> None:
    config_dir = output / ".matplotlib"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(config_dir.resolve())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    opponents = list(rows[0]["curve"][0]["validation"]["results"])
    columns = 2
    lines = (len(opponents) + columns - 1) // columns
    fig, axes = plt.subplots(lines, columns, figsize=(11, 3.6 * lines),
                             squeeze=False)
    for ax, opponent in zip(axes.flat, opponents):
        for seed_row in rows:
            xs = [entry["traversals_per_player"] for entry in seed_row["curve"]]
            ys = [entry["validation"]["results"][opponent]["net_chips_per_hand"]
                  for entry in seed_row["curve"]]
            ax.plot(xs, ys, marker="o", alpha=0.45, label=f"seed {seed_row['seed']}")
        shared = sorted(set.intersection(*(
            {entry["traversals_per_player"] for entry in row["curve"]}
            for row in rows)))
        averages = [mean(next(entry["validation"]["results"][opponent]
                              ["net_chips_per_hand"] for entry in row["curve"]
                              if entry["traversals_per_player"] == step)
                         for row in rows) for step in shared]
        ax.plot(shared, averages, color="black", linewidth=2, marker="s",
                label="seed mean")
        ax.axhline(0, color="gray", linewidth=0.8)
        label = "earlier policy" if opponent.startswith("checkpoint:") else opponent
        ax.set(title=label, xlabel="Sampled traversals per player",
               ylabel="Net chips per hand")
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(opponents):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "learning_curve.png", dpi=150)
    plt.close(fig)


def campaign(*, seeds: tuple[int, ...] = (42, 43, 44),
             iterations: int = 20, traversals_per_player: int = 20,
             value_steps: int = 100, policy_steps: int = 500,
             batch_size: int = 128, reservoir_capacity: int = 100_000,
             hidden_size: int = 128, learning_rate: float = 0.001,
             negative_regret_fallback: str = "uniform",
             probe_fraction: float = 0.1,
             opponent_exploration: float = 0.0,
             baseline_learning_rate: float = 0.0,
             stratify_advantage_by_street: bool = False,
             workers: int = 1,
             checkpoint_every: int = 5, validation_pairs: int = 200,
             test_pairs: int = 1000, validation_seed: int = 51001,
             test_seed: int = 91001,
             opponent_checkpoints: tuple[Path, ...] = (),
             output: Path = Path("results/holdem_learning_curve"),
             checkpoint_dir: Path = Path("checkpoints/holdem_learning_curve")) -> dict:
    if (not seeds or len(set(seeds)) != len(seeds) or
            min(iterations, traversals_per_player, value_steps, policy_steps,
                batch_size, reservoir_capacity, hidden_size, checkpoint_every,
                validation_pairs, test_pairs) < 1 or learning_rate <= 0 or
                validation_seed == test_seed or
            negative_regret_fallback not in ("uniform", "argmax") or
            not 0 <= probe_fraction < 1 or not 0 <= opponent_exploration < 1 or
            not 0 <= baseline_learning_rate <= 1 or workers < 1):
        raise ValueError("Invalid campaign settings")
    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        seed_output = output / f"seed{seed}"
        seed_checkpoints = checkpoint_dir / f"seed{seed}"
        latest = seed_checkpoints / "trainer_latest.pt"
        train(iterations=iterations,
              traversals_per_player=traversals_per_player,
              value_steps=value_steps, policy_steps=policy_steps,
              batch_size=batch_size, reservoir_capacity=reservoir_capacity,
              hidden_size=hidden_size, learning_rate=learning_rate,
              negative_regret_fallback=negative_regret_fallback,
              probe_fraction=probe_fraction,
              opponent_exploration=opponent_exploration,
              baseline_learning_rate=baseline_learning_rate,
              stratify_advantage_by_street=stratify_advantage_by_street,
              workers=workers,
              seed=seed, eval_pairs=validation_pairs,
              checkpoint_every=checkpoint_every,
              validation_seed=validation_seed,
              opponent_checkpoints=opponent_checkpoints,
              resume_from=latest if latest.exists() else None,
              output=seed_output, checkpoint_dir=seed_checkpoints)
        curve = json.loads((seed_output / "learning_curve.json").read_text(
            encoding="utf-8"))["rows"]
        selected = max(curve, key=_robust_validation_score)
        selected_path = Path(selected["policy_checkpoint"])
        policy = NeuralPolicy.load(selected_path, seed=seed + 70_000)
        held_out = benchmark(policy, pairs=test_pairs, seed=test_seed,
                             opponent_checkpoints=opponent_checkpoints)
        row = {"seed": seed, "curve": curve,
               "selected_iteration": selected["iteration"],
               "selected_traversals_per_player": selected["traversals_per_player"],
               "selection_score": _robust_validation_score(selected),
               "selected_policy": str(selected_path),
               "held_out_test": held_out}
        runs.append(row)
        _write_json(output / "summary.json", {"runs": runs, "complete": False})
    opponents = list(runs[0]["held_out_test"]["results"])
    aggregates = {}
    for opponent in opponents:
        values = [row["held_out_test"]["results"][opponent]["net_chips_per_hand"]
                  for row in runs]
        aggregates[opponent] = {"mean_net_chips_per_hand": mean(values),
                                "seed_sd": stdev(values) if len(values) > 1 else 0.0,
                                "by_seed": values}
    reference = None
    if opponent_checkpoints:
        reference_path = Path(opponent_checkpoints[0])
        reference_policy = NeuralPolicy.load(reference_path, seed=test_seed + 1)
        reference = {"checkpoint": str(reference_path),
                     "held_out_test": benchmark(
                         reference_policy, pairs=test_pairs, seed=test_seed,
                         opponent_checkpoints=opponent_checkpoints)}
    settings = {"seeds": list(seeds), "iterations": iterations,
                "traversals_per_player_per_iteration": traversals_per_player,
                "value_steps": value_steps, "policy_steps": policy_steps,
                "batch_size": batch_size, "reservoir_capacity": reservoir_capacity,
                "hidden_size": hidden_size, "learning_rate": learning_rate,
                "negative_regret_fallback": negative_regret_fallback,
                "probe_fraction": probe_fraction,
                "opponent_exploration": opponent_exploration,
                "baseline_learning_rate": baseline_learning_rate,
                "stratify_advantage_by_street": stratify_advantage_by_street,
                "checkpoint_every": checkpoint_every,
                "validation_pairs": validation_pairs, "test_pairs": test_pairs,
                "validation_seed": validation_seed, "test_seed": test_seed,
                "opponent_checkpoints": [str(path) for path in opponent_checkpoints],
                "selection": "highest worst opponent payoff excluding random, on validation deals"}
    report = {"settings": settings, "runs": runs,
              "held_out_aggregate": aggregates,
              "reference_policy": reference, "complete": True}
    _write_json(output / "summary.json", report)
    lines = ["# Hold'em sampled Deep CFR learning curve", "",
             "Policies are selected using validation deals by maximizing the "
             "worst non-random opponent payoff. Test deals use a separate seed. "
             "All values are net chips per hand; higher is better. "
             "This is a fixed-opponent evaluation, not exploitability.", "",
             "| Seed | Selected iteration | Traversals/player | " +
             " | ".join("earlier policy" if name.startswith("checkpoint:") else name
                        for name in opponents) + " |",
             "| ---: | ---: | ---: | " + " | ".join("---:" for _ in opponents) + " |"]
    for row in runs:
        scores = [row["held_out_test"]["results"][name]["net_chips_per_hand"]
                  for name in opponents]
        lines.append(f"| {row['seed']} | {row['selected_iteration']} | "
                     f"{row['selected_traversals_per_player']} | " +
                     " | ".join(f"{value:+.3f}" for value in scores) + " |")
    if reference is not None:
        scores = [reference["held_out_test"]["results"][name]["net_chips_per_hand"]
                  for name in opponents]
        lines.append("| Earlier policy | — | — | " +
                     " | ".join(f"{value:+.3f}" for value in scores) + " |")
    lines.extend(["", "Mean across seeds: " + ", ".join(
        f"{name} {aggregates[name]['mean_net_chips_per_hand']:+.3f}"
        for name in opponents) + ".", "",
        "The [learning-curve plot](learning_curve.png) shows each seed and "
        "their mean at common traversal budgets. Per-checkpoint validation "
        "intervals and per-seed held-out intervals are in `summary.json`.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _plot_curve(runs, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--traversals-per-player", type=int, default=20)
    parser.add_argument("--value-steps", type=int, default=100)
    parser.add_argument("--policy-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reservoir-capacity", type=int, default=100_000)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--negative-regret-fallback", choices=("uniform", "argmax"),
                        default="uniform")
    parser.add_argument("--probe-fraction", type=float, default=0.1)
    parser.add_argument("--opponent-exploration", type=float, default=0.0)
    parser.add_argument("--baseline-learning-rate", type=float, default=0.0)
    parser.add_argument("--stratify-advantage-by-street", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Split each iteration's traversal collection across "
                             "this many worker processes per seed.")
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--validation-pairs", type=int, default=200)
    parser.add_argument("--test-pairs", type=int, default=1000)
    parser.add_argument("--validation-seed", type=int, default=51001)
    parser.add_argument("--test-seed", type=int, default=91001)
    parser.add_argument("--opponent-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path,
                        default=Path("results/holdem_learning_curve"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/holdem_learning_curve"))
    args = vars(parser.parse_args())
    args["seeds"] = tuple(args["seeds"])
    args["opponent_checkpoints"] = tuple(args.pop("opponent_checkpoint"))
    report = campaign(**args)
    print(json.dumps({"settings": report["settings"],
                      "held_out_aggregate": report["held_out_aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
