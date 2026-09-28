"""Five-seed fixed-budget NFSP benchmark on fixed-limit Leduc."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.agents.neural_policy import NeuralPolicy
from src.evaluation.leduc_exact import (
    UniformPolicy, best_response, exact_against_random, exact_match,
)
from src.training.train_nfsp import evaluate, train_nfsp


def benchmark(*, seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
              hands: int = 30_000, eval_every: int = 10_000,
              cfr_checkpoint: Path = Path("checkpoints/leduc_cfr/agent_2000.json"),
              output: Path = Path("results/leduc_benchmark")) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique seeds")
    output.mkdir(parents=True, exist_ok=True)
    uniform = UniformPolicy()
    cfr = LeducCFRAgent.load(cfr_checkpoint)
    cfr_worst = best_response(cfr)
    cfr_reference = {"checkpoint": str(cfr_checkpoint),
                     "exploitability": cfr_worst["exploitability"],
                     "vs_random": exact_against_random(cfr)}
    uniform_worst = best_response(uniform)
    baseline = {"vs_random": exact_against_random(uniform),
                "worst_case_by_seat": uniform_worst["worst_case_by_seat"],
                "exploitability": uniform_worst["exploitability"]}
    rows = []
    for seed in seeds:
        training_output = Path(f"results/leduc_nfsp_seed{seed}")
        checkpoint_dir = Path(f"checkpoints/leduc_nfsp_seed{seed}")
        checkpoint = checkpoint_dir / f"policy_{hands}.pt"
        metrics_path = training_output / "metrics.json"
        valid = False
        if checkpoint.is_file() and metrics_path.is_file():
            report = json.loads(metrics_path.read_text(encoding="utf-8"))
            settings = report.get("settings", {})
            valid = (settings.get("algorithm_version") == 2 and
                     settings.get("game") == "leduc" and
                     settings.get("seed") == seed and settings.get("hands") == hands and
                     settings.get("eval_every") == eval_every and
                     settings.get("initial_checkpoint") is None and
                     report.get("metrics", [{}])[-1].get("hand") == hands)
        if not valid:
            print(f"Training Leduc NFSP seed {seed}", flush=True)
            train_nfsp(game="leduc", hands=hands, seed=seed,
                       eval_every=eval_every, output=training_output,
                       checkpoint_dir=checkpoint_dir)
        else:
            print(f"Reusing Leduc NFSP seed {seed}", flush=True)
        policy = NeuralPolicy.load(checkpoint)
        evaluation = evaluate(policy)
        evaluation["vs_cfr"] = exact_match(policy, cfr)
        rows.append({"seed": seed, "checkpoint": str(checkpoint),
                     "evaluation": evaluation})
        (output / "progress.json").write_text(json.dumps(rows, indent=2) + "\n",
                                               encoding="utf-8")
    aggregate = {}
    for metric in ("vs_random", "vs_cfr", "exploitability"):
        scores = [(row["evaluation"][metric] if metric == "exploitability"
                   else row["evaluation"][metric]["mean_reward"]) for row in rows]
        aggregate[metric] = {"mean": statistics.mean(scores),
                             "sd": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                             "minimum": min(scores), "maximum": max(scores)}
    aggregate["exploitability"]["improved_count"] = sum(
        row["evaluation"]["exploitability"] < baseline["exploitability"]
        for row in rows)
    report = {"settings": {"seeds": list(seeds), "hands": hands,
                           "eval_every": eval_every,
                           "cfr_checkpoint": str(cfr_checkpoint)},
              "uniform_baseline": baseline, "cfr_reference": cfr_reference,
              "runs": rows, "aggregate": aggregate}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "checkpoint", "vs_random_seat0", "vs_random_seat1",
                         "vs_random_mean", "vs_cfr_seat0", "vs_cfr_seat1", "vs_cfr_mean",
                         "worst_seat0", "worst_seat1", "exploitability"])
        for row in rows:
            evaluation = row["evaluation"]
            writer.writerow([row["seed"], row["checkpoint"],
                             *evaluation["vs_random"]["by_seat"],
                             evaluation["vs_random"]["mean_reward"],
                             *evaluation["vs_cfr"]["by_seat"],
                             evaluation["vs_cfr"]["mean_reward"],
                             *evaluation["worst_case_by_seat"],
                             evaluation["exploitability"]])
    lines = ["# Leduc NFSP benchmark", "",
             "Two-player six-card fixed-limit Leduc with two betting rounds "
             "and one raise per round. Each NFSP agent starts from random "
             f"weights and trains for {hands:,} hands. Evaluation enumerates "
             "all private/public deals and action branches; there is no hand "
             "sampling error. The uniform legal-action policy is the initial "
             "strategy reference, not an equilibrium benchmark.", "",
             f"Uniform exploitability: {baseline['exploitability']:.4f} chips/hand; "
             f"NFSP mean: {aggregate['exploitability']['mean']:.4f} ± "
             f"{aggregate['exploitability']['sd']:.4f}; improved in "
             f"{aggregate['exploitability']['improved_count']}/{len(rows)} seeds.", "",
             f"Uniform payoff vs random: {baseline['vs_random']['mean_reward']:+.4f}; "
             f"NFSP mean: {aggregate['vs_random']['mean']:+.4f} ± "
             f"{aggregate['vs_random']['sd']:.4f} chips/hand.", "",
             f"CFR reference exploitability after 2,000 iterations: "
             f"{cfr_reference['exploitability']:.4f}; NFSP mean payoff "
             f"against CFR: {aggregate['vs_cfr']['mean']:+.4f} ± "
             f"{aggregate['vs_cfr']['sd']:.4f} chips/hand.", "",
             "| Seed | Vs random | Vs CFR | Exploitability |",
             "| ---: | ---: | ---: | ---: |"]
    for row in rows:
        evaluation = row["evaluation"]
        lines.append(f"| {row['seed']} | {evaluation['vs_random']['mean_reward']:+.4f} | "
                     f"{evaluation['vs_cfr']['mean_reward']:+.4f} | "
                     f"{evaluation['exploitability']:.4f} |")
    lines.extend(["", "Lower exploitability is better. The tabular CFR "
                  "policy is a learned reference, not an exact solved "
                  "equilibrium. No checkpoint selection is applied to the "
                  "fixed NFSP final results.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("vs_random", "exploitability")):
        scores = [(row["evaluation"][metric] if metric == "exploitability"
                   else row["evaluation"][metric]["mean_reward"]) for row in rows]
        baseline_value = (baseline[metric] if metric == "exploitability"
                          else baseline[metric]["mean_reward"])
        cfr_value = (cfr_reference[metric] if metric == "exploitability"
                     else cfr_reference[metric]["mean_reward"])
        ax.plot([row["seed"] for row in rows], scores, marker="o", label="NFSP final")
        ax.axhline(baseline_value, color="gray", linestyle="--", label="Uniform")
        ax.axhline(cfr_value, color="tab:green", linestyle=":", label="CFR reference")
        ax.set_title(metric)
        ax.set_xlabel("Seed")
        ax.set_ylabel("Chips / hand")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=30_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--cfr-checkpoint", type=Path,
                        default=Path("checkpoints/leduc_cfr/agent_2000.json"))
    args = parser.parse_args()
    benchmark(hands=args.hands, eval_every=args.eval_every,
              cfr_checkpoint=args.cfr_checkpoint)


if __name__ == "__main__":
    main()
