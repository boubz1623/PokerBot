"""Compare fixed-budget NFSP average policies with the existing DQN runs."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents.cfr_agent import CFRAgent
from src.agents.neural_policy import NeuralPolicy
from src.training.train_nfsp import evaluate, train_nfsp


METRICS = ("vs_random", "vs_equilibrium", "vs_cfr", "exploitability")


def value(evaluation: dict, metric: str) -> float:
    return (evaluation[metric] if metric == "exploitability"
            else evaluation[metric]["mean_reward"])


def benchmark(*, dqn_summary: Path = Path("results/multi_seed/summary.json"),
              cfr_checkpoint: Path = Path("checkpoints/cfr/agent_20000.json"),
              hands: int = 30_000, eval_every: int = 5_000,
              output: Path = Path("results/nfsp_benchmark")) -> dict:
    baseline = json.loads(dqn_summary.read_text(encoding="utf-8"))
    cfr = CFRAgent.load(cfr_checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in baseline["runs"]:
        seed = run["seed"]
        initial_path = Path(run["initial"]["checkpoint"])
        training_output = Path(f"results/nfsp_seed{seed}")
        checkpoint_dir = Path(f"checkpoints/nfsp_seed{seed}")
        final_path = checkpoint_dir / f"policy_{hands}.pt"
        metrics_path = training_output / "metrics.json"
        cached = None
        if metrics_path.is_file() and final_path.is_file():
            candidate = json.loads(metrics_path.read_text(encoding="utf-8"))
            settings = candidate.get("settings", {})
            if (settings.get("algorithm_version") == 2 and settings.get("hands") == hands
                    and settings.get("seed") == seed and settings.get("eval_every") == eval_every
                    and settings.get("initial_checkpoint") == str(initial_path)
                    and settings.get("cfr_checkpoint") == str(cfr_checkpoint)
                    and candidate.get("metrics", [{}])[-1].get("hand") == hands):
                cached = candidate
        if cached is None:
            print(f"Training NFSP seed {seed}", flush=True)
            train_nfsp(initial_checkpoint=initial_path,
                       cfr_checkpoint=cfr_checkpoint, hands=hands,
                       seed=seed, eval_every=eval_every,
                       output=training_output, checkpoint_dir=checkpoint_dir)
        else:
            print(f"Reusing NFSP seed {seed}", flush=True)
        policy = NeuralPolicy.load(final_path)
        rows.append({"seed": seed, "initial": run["initial"],
                     "dqn_self_play_final": run["final"],
                     "nfsp_final": {"checkpoint": str(final_path),
                                    **evaluate(policy, cfr)}})
        (output / "progress.json").write_text(json.dumps(rows, indent=2) + "\n",
                                               encoding="utf-8")
    stages = ("initial", "dqn_self_play_final", "nfsp_final")
    aggregate = {}
    for metric in METRICS:
        aggregate[metric] = {}
        for stage in stages:
            scores = [value(row[stage], metric) for row in rows]
            aggregate[metric][stage] = {"mean": statistics.mean(scores),
                                        "sd": statistics.stdev(scores) if len(scores) > 1 else 0.0}
        aggregate[metric]["nfsp_better_than_dqn_count"] = sum(
            value(row["nfsp_final"], metric) < value(row["dqn_self_play_final"], metric)
            if metric == "exploitability" else
            value(row["nfsp_final"], metric) > value(row["dqn_self_play_final"], metric)
            for row in rows)
    report = {"settings": {"hands": hands, "eval_every": eval_every,
                           "dqn_summary": str(dqn_summary),
                           "cfr_checkpoint": str(cfr_checkpoint)},
              "runs": rows, "aggregate": aggregate}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "stage", "checkpoint", *METRICS])
        for row in rows:
            for stage in stages:
                writer.writerow([row["seed"], stage, row[stage]["checkpoint"],
                                 *(value(row[stage], metric) for metric in METRICS)])
    lines = ["# Kuhn NFSP benchmark", "",
             f"{len(rows)} paired seeds; each policy was evaluated at a fixed "
             f"{hands:,}-hand NFSP endpoint. All payoffs and best responses "
             "enumerate the full Kuhn tree, with equal seat weight. The DQN "
             "baseline has the same random-opponent pretraining and self-play "
             "budget. NFSP evaluation uses its average-policy network.", "",
             "| Metric (chips/hand) | Initial DQN | DQN self-play final | NFSP final | "
             "NFSP better than DQN |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for metric in METRICS:
        row = aggregate[metric]
        lines.append(f"| {metric} | {row['initial']['mean']:+.4f} ± {row['initial']['sd']:.4f} | "
                     f"{row['dqn_self_play_final']['mean']:+.4f} ± "
                     f"{row['dqn_self_play_final']['sd']:.4f} | "
                     f"{row['nfsp_final']['mean']:+.4f} ± {row['nfsp_final']['sd']:.4f} | "
                     f"{row['nfsp_better_than_dqn_count']}/{len(rows)} |")
    lines.extend(["", "Exploitability is lower-is-better; other payoffs are "
                  "higher-is-better. A zero payoff against the equilibrium "
                  "reference does not establish equilibrium. Five seeds show "
                  "run-to-run variation, not generalization to larger poker games.", "",
                  "| Seed | DQN final exploitability | NFSP exploitability | "
                  "DQN vs random | NFSP vs random |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for row in rows:
        lines.append(f"| {row['seed']} | {value(row['dqn_self_play_final'], 'exploitability'):.4f} | "
                     f"{value(row['nfsp_final'], 'exploitability'):.4f} | "
                     f"{value(row['dqn_self_play_final'], 'vs_random'):+.4f} | "
                     f"{value(row['nfsp_final'], 'vs_random'):+.4f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, metric in zip(axes.flat, METRICS):
        for stage, label in (("initial", "Initial DQN"),
                             ("dqn_self_play_final", "DQN self-play"),
                             ("nfsp_final", "NFSP average policy")):
            ax.plot([row["seed"] for row in rows],
                    [value(row[stage], metric) for row in rows], marker="o", label=label)
        ax.set_title(metric)
        ax.set_ylabel("Chips / hand")
    axes[1, 0].set_xlabel("Seed")
    axes[1, 1].set_xlabel("Seed")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--dqn-summary", type=Path,
                        default=Path("results/multi_seed/summary.json"))
    parser.add_argument("--cfr-checkpoint", type=Path,
                        default=Path("checkpoints/cfr/agent_20000.json"))
    args = parser.parse_args()
    benchmark(dqn_summary=args.dqn_summary, cfr_checkpoint=args.cfr_checkpoint,
              hands=args.hands, eval_every=args.eval_every)


if __name__ == "__main__":
    main()
