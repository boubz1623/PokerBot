"""Paired multi-seed online Deep CFR versus equal-traversal tabular MCCFR."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.train_deep_cfr import train_deep_cfr


def benchmark(*, games: tuple[str, ...] = ("kuhn", "leduc"),
              seeds: tuple[int, ...] = (42, 43, 44),
              iterations: int = 40, traversals_per_player: int = 50,
              value_steps: int = 100, policy_steps: int = 1_000,
              batch_size: int = 128, reservoir_capacity: int = 100_000,
              output: Path = Path("results/deep_cfr_benchmark"),
              checkpoint_dir: Path = Path("checkpoints/deep_cfr_benchmark")) -> dict:
    if (not games or any(game not in ("kuhn", "leduc") for game in games) or
            len(set(games)) != len(games) or not seeds or
            len(set(seeds)) != len(seeds)):
        raise ValueError("Games and seeds must be nonempty, valid and distinct")
    if min(iterations, traversals_per_player, value_steps, policy_steps,
           batch_size, reservoir_capacity) < 1:
        raise ValueError("All counts and capacities must be positive")
    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    settings = {"games": list(games), "seeds": list(seeds),
                "iterations": iterations, "traversals_per_player": traversals_per_player,
                "value_steps": value_steps, "policy_steps": policy_steps,
                "batch_size": batch_size, "reservoir_capacity": reservoir_capacity}
    for game in games:
        for seed in seeds:
            report = train_deep_cfr(
                game=game, iterations=iterations,
                traversals_per_player=traversals_per_player,
                value_steps=value_steps, policy_steps=policy_steps,
                batch_size=batch_size, reservoir_capacity=reservoir_capacity,
                seed=seed, output=output / game / f"seed{seed}",
                checkpoint_dir=checkpoint_dir / game / f"seed{seed}")
            rows.append({"game": game, "seed": seed,
                         "deep_cfr_exploitability": report["deep_cfr"]["exploitability"],
                         "sampled_average_exploitability": report["sampled_average"]["exploitability"],
                         "tabular_mccfr_exploitability": report["tabular_mccfr"]["exploitability"],
                         "traversals_per_player": report["deep_cfr"]["traversals_per_player"],
                         "visited_information_sets": report["deep_cfr"]["visited_information_sets"],
                         "strategy_sample_information_sets": report["deep_cfr"]["strategy_sample_information_sets"],
                         "total_information_sets": report["deep_cfr"]["total_information_sets"],
                         "neural_training_seconds": sum(report["deep_cfr"][key] for key in (
                             "traversal_seconds", "value_fitting_seconds",
                             "policy_fitting_seconds")),
                         "tabular_training_seconds": report["tabular_mccfr"]["training_seconds"],
                         "report": str(output / game / f"seed{seed}" / "metrics.json")})
            (output / "summary.json").write_text(json.dumps(
                {"settings": settings, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    aggregates = []
    for game in games:
        selected = [row for row in rows if row["game"] == game]
        neural = [row["deep_cfr_exploitability"] for row in selected]
        sampled = [row["sampled_average_exploitability"] for row in selected]
        tabular = [row["tabular_mccfr_exploitability"] for row in selected]
        aggregates.append({"game": game, "neural_mean": mean(neural),
                           "neural_sd": stdev(neural) if len(neural) > 1 else 0.0,
                           "sampled_mean": mean(sampled),
                           "sampled_sd": stdev(sampled) if len(sampled) > 1 else 0.0,
                           "tabular_mean": mean(tabular),
                           "tabular_sd": stdev(tabular) if len(tabular) > 1 else 0.0,
                           "paired_difference_mean": mean(n - t for n, t in zip(neural, tabular))})
    result = {"settings": settings, "runs": rows, "aggregate": aggregates}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                         encoding="utf-8")
    lines = ["# Online Deep CFR versus tabular MCCFR", "",
             "Each pair uses the same number of external-sampling traversals per "
             "player. Lower exact exploitability is better. Deep CFR uses "
             "iteration-weighted samples and extra neural fitting time; the "
             "tabular control uses vanilla MCCFR. The sampled average is the "
             "iteration-weighted empirical strategy memory before neural "
             "policy fitting. These are traversal-matched, not time-matched, "
             "results.", "",
             "| Game | Seed | Traversals/player | Neural average | Sampled average | Tabular MCCFR | Strategy sample coverage |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['game']} | {row['seed']} | "
                     f"{row['traversals_per_player']} | "
                     f"{row['deep_cfr_exploitability']:.6f} | "
                     f"{row['sampled_average_exploitability']:.6f} | "
                     f"{row['tabular_mccfr_exploitability']:.6f} | "
                     f"{row['strategy_sample_information_sets']}/{row['total_information_sets']} |")
    lines.extend(["", "| Game | Neural mean ± SD | Sampled mean ± SD | Tabular mean ± SD |",
                  "| --- | ---: | ---: | ---: |"])
    for row in aggregates:
        lines.append(f"| {row['game']} | {row['neural_mean']:.6f} ± "
                     f"{row['neural_sd']:.6f} | {row['sampled_mean']:.6f} ± "
                     f"{row['sampled_sd']:.6f} | {row['tabular_mean']:.6f} ± "
                     f"{row['tabular_sd']:.6f} |")
    lines.extend(["", "The neural policy is learned from strategy samples while "
                  "advantage networks select actions during the traversals. "
                  "Per-seed JSON includes fitting time, memory counts, and "
                  "loadable model paths.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axes = plt.subplots(1, len(games), figsize=(5.5 * len(games), 4), squeeze=False)
    for ax, game in zip(axes[0], games):
        selected = [row for row in rows if row["game"] == game]
        positions = range(len(selected))
        ax.bar([x - 0.25 for x in positions],
               [row["deep_cfr_exploitability"] for row in selected], width=0.25,
               label="Neural average")
        ax.bar(list(positions),
               [row["sampled_average_exploitability"] for row in selected], width=0.25,
               label="Sampled average")
        ax.bar([x + 0.25 for x in positions],
               [row["tabular_mccfr_exploitability"] for row in selected], width=0.25,
               label="Tabular MCCFR")
        ax.set_xticks(list(positions), [str(row["seed"]) for row in selected])
        ax.set(xlabel="Seed", ylabel="Exact exploitability", title=game.title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", nargs="+", choices=("kuhn", "leduc"),
                        default=["kuhn", "leduc"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--traversals-per-player", type=int, default=50)
    parser.add_argument("--value-steps", type=int, default=100)
    parser.add_argument("--policy-steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reservoir-capacity", type=int, default=100_000)
    parser.add_argument("--output", type=Path, default=Path("results/deep_cfr_benchmark"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/deep_cfr_benchmark"))
    args = parser.parse_args()
    benchmark(games=tuple(args.games), seeds=tuple(args.seeds),
              iterations=args.iterations,
              traversals_per_player=args.traversals_per_player,
              value_steps=args.value_steps, policy_steps=args.policy_steps,
              batch_size=args.batch_size,
              reservoir_capacity=args.reservoir_capacity,
              output=args.output, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
