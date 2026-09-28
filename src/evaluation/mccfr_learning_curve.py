"""Longer multi-seed Leduc MCCFR convergence check using exact best responses."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.training.train_mccfr import ExternalSamplingMCCFR, exploitability


def learning_curve(*, seeds: tuple[int, ...] = (42, 43, 44),
                   milestones: tuple[int, ...] = (0, 1_000, 5_000, 10_000, 20_000),
                   output: Path = Path("results/leduc_mccfr_curve"),
                   checkpoint_dir: Path = Path("checkpoints/leduc_mccfr_curve")) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    if not milestones or milestones[0] != 0 or any(
            later <= earlier for earlier, later in zip(milestones, milestones[1:])):
        raise ValueError("milestones must begin at zero and increase")
    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        trainer = ExternalSamplingMCCFR("leduc", seed)
        elapsed = 0.0
        for milestone in milestones:
            start = perf_counter()
            while trainer.iterations < milestone:
                trainer.step()
            elapsed += perf_counter() - start
            agent = trainer.average_agent()
            checkpoint = checkpoint_dir / f"seed{seed}_agent_{milestone}.json"
            agent.save(checkpoint, iterations=milestone)
            row = {"seed": seed, "iterations": milestone,
                   "training_seconds": elapsed,
                   "decision_visits": trainer.decision_visits,
                   "exploitability": exploitability("leduc", agent),
                   "checkpoint": str(checkpoint)}
            rows.append(row)
            print(f"seed={seed} iterations={milestone} time={elapsed:.2f}s "
                  f"exploitability={row['exploitability']:.6f}", flush=True)
            (output / "summary.json").write_text(json.dumps(
                {"settings": {"seeds": list(seeds), "milestones": list(milestones),
                              "timing": "MCCFR updates only; exact evaluation and I/O excluded"},
                 "runs": rows}, indent=2) + "\n", encoding="utf-8")
    aggregates = []
    for milestone in milestones:
        values = [row["exploitability"] for row in rows
                  if row["iterations"] == milestone]
        aggregates.append({"iterations": milestone, "mean": mean(values),
                           "sd": stdev(values) if len(values) > 1 else 0.0})
    result = {"settings": {"seeds": list(seeds), "milestones": list(milestones),
                           "timing": "MCCFR updates only; exact evaluation and I/O excluded"},
              "runs": rows, "aggregate": aggregates}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                         encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for seed in seeds:
        selected = [row for row in rows if row["seed"] == seed]
        ax.plot([row["iterations"] for row in selected],
                [row["exploitability"] for row in selected], alpha=0.4,
                marker=".", label=f"seed {seed}")
    ax.plot(milestones, [row["mean"] for row in aggregates], color="black",
            linewidth=2, marker="o", label="mean")
    ax.set(xlabel="MCCFR iterations", ylabel="Exact exploitability (chips/hand)",
           title="Leduc external-sampling MCCFR")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "exploitability.png", dpi=150)
    plt.close(fig)
    lines = ["# Leduc MCCFR learning curve", "",
             "Three seeded runs at fixed iteration counts. Exploitability is exact; "
             "training time excludes initialization, evaluation, and output. "
             "Lower is better.", "",
             "| Iterations | Mean exploitability | SD | Mean training seconds |",
             "| ---: | ---: | ---: | ---: |"]
    for aggregate in aggregates:
        milestone = aggregate["iterations"]
        seconds = mean(row["training_seconds"] for row in rows
                       if row["iterations"] == milestone)
        lines.append(f"| {milestone} | {aggregate['mean']:.6f} | "
                     f"{aggregate['sd']:.6f} | {seconds:.2f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--milestones", nargs="+", type=int,
                        default=[0, 1_000, 5_000, 10_000, 20_000])
    parser.add_argument("--output", type=Path, default=Path("results/leduc_mccfr_curve"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/leduc_mccfr_curve"))
    args = parser.parse_args()
    learning_curve(seeds=tuple(args.seeds), milestones=tuple(args.milestones),
                   output=args.output, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
