"""Compare full-tree CFR and external-sampling MCCFR at equal training time."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from src.training.train_cfr import CFRTrainer
from src.training.train_leduc_cfr import LeducCFRTrainer
from src.training.train_mccfr import ExternalSamplingMCCFR, exploitability


def run_budget(trainer, seconds: float) -> float:
    """Time only updates; setup, exact evaluation, and JSON I/O are excluded."""
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    start = perf_counter()
    deadline = start + seconds
    while perf_counter() < deadline or trainer.iterations == 0:
        trainer.step()
    return perf_counter() - start


def benchmark(*, kuhn_seconds: float = 2.0, leduc_seconds: float = 5.0,
              seeds: tuple[int, ...] = (42, 43, 44),
              output: Path = Path("results/mccfr_benchmark"),
              checkpoint_dir: Path = Path("checkpoints/mccfr_benchmark")) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    if kuhn_seconds <= 0 or leduc_seconds <= 0:
        raise ValueError("time budgets must be positive")
    output = Path(output)
    checkpoint_dir = Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for game, seconds, baseline_class in (
            ("kuhn", kuhn_seconds, CFRTrainer),
            ("leduc", leduc_seconds, LeducCFRTrainer)):
        for method, seed in [("full_tree_cfr", None)] + [
                ("external_sampling_mccfr", seed) for seed in seeds]:
            trainer = (baseline_class() if seed is None else
                       ExternalSamplingMCCFR(game, seed))
            elapsed = run_budget(trainer, seconds)
            agent = trainer.average_agent()
            checkpoint = checkpoint_dir / game / (
                f"{method}.json" if seed is None else f"{method}_seed{seed}.json")
            agent.save(checkpoint, iterations=trainer.iterations)
            row = {"game": game, "method": method, "seed": seed,
                   "budget_seconds": seconds, "training_seconds": elapsed,
                   "iterations": trainer.iterations,
                   "exploitability": exploitability(game, agent),
                   "checkpoint": str(checkpoint)}
            if seed is not None:
                row["decision_visits"] = trainer.decision_visits
            rows.append(row)
            print(f"{game} {method} seed={seed} iterations={trainer.iterations} "
                  f"time={elapsed:.3f}s exploitability={row['exploitability']:.6f}",
                  flush=True)

    result = {"settings": {"kuhn_seconds": kuhn_seconds,
                           "leduc_seconds": leduc_seconds,
                           "seeds": list(seeds),
                           "timing": "updates only; initialization, evaluation and I/O excluded"},
              "runs": rows}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n",
                                         encoding="utf-8")
    lines = ["# Full-tree CFR vs external-sampling MCCFR", "",
             "Both methods train for the same wall-clock budget on this machine. "
             "Timing covers policy updates only; initialization, exact best-response "
             "evaluation, and checkpoint I/O are excluded. Lower exploitability is better. "
             "MCCFR varies by sampled chance and opponent actions.", "",
             "| Game | Method | Seed | Seconds | Iterations | Exploitability |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['game']} | {row['method']} | "
                     f"{row['seed'] if row['seed'] is not None else '—'} | "
                     f"{row['training_seconds']:.3f} | {row['iterations']} | "
                     f"{row['exploitability']:.6f} |")
    lines.extend(["", "| Game | MCCFR mean exploitability | MCCFR SD | Full-tree exploitability |",
                  "| --- | ---: | ---: | ---: |"])
    for game in ("kuhn", "leduc"):
        sampled = [row["exploitability"] for row in rows
                   if row["game"] == game and row["seed"] is not None]
        baseline = next(row["exploitability"] for row in rows
                        if row["game"] == game and row["seed"] is None)
        lines.append(f"| {game} | {mean(sampled):.6f} | "
                     f"{stdev(sampled) if len(sampled) > 1 else 0.0:.6f} | "
                     f"{baseline:.6f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kuhn-seconds", type=float, default=2.0)
    parser.add_argument("--leduc-seconds", type=float, default=5.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output", type=Path, default=Path("results/mccfr_benchmark"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/mccfr_benchmark"))
    args = parser.parse_args()
    benchmark(kuhn_seconds=args.kuhn_seconds, leduc_seconds=args.leduc_seconds,
              seeds=tuple(args.seeds), output=args.output,
              checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
