"""Repeat DQN and self-play training, then compare exact Kuhn payoffs.

Default: five random-training seeds (42..46), each with 30,000 random-opponent
hands and 30,000 additional self-play hands. The existing seed-42/43 run is
reused only when its recorded settings match these defaults.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.agents.cfr_agent import CFRAgent
from src.agents.dqn_agent import DQNAgent
from src.agents.equilibrium_agent import EquilibriumAgent
from src.evaluation.equilibrium_benchmark import (
    exact_against_equilibrium, exact_against_random, exact_match_mixed,
)
from src.evaluation.kuhn_exact import best_response
from src.training.train_dqn import train as train_dqn
from src.training.train_self_play import train_self_play


METRICS = ("vs_random", "vs_equilibrium", "vs_cfr", "exploitability")


def _valid_report(path: Path, expected: dict, checkpoint: Path,
                  *, needs_selection: bool = False) -> dict | None:
    if not path.is_file() or not checkpoint.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if any(report["settings"].get(key) != value for key, value in expected.items()):
            return None
        if report["metrics"][-1]["episode"] != expected["episodes"]:
            return None
        if needs_selection:
            if not Path(report["selected_checkpoint"]["checkpoint"]).is_file():
                return None
        return report
    except (OSError, KeyError, IndexError, ValueError, TypeError):
        return None


def _evaluate(path: Path, reference: EquilibriumAgent, cfr: CFRAgent) -> dict:
    agent = DQNAgent.load(path)
    worst = best_response(agent)
    return {"checkpoint": str(path),
            "vs_random": exact_against_random(agent),
            "vs_equilibrium": exact_against_equilibrium(agent, reference),
            "vs_cfr": exact_match_mixed(agent, cfr),
            "worst_case_by_seat": worst["worst_case_by_seat"],
            "exploitability": -worst["mean_worst_case"]}


def _measure(record: dict, metric: str) -> float:
    return record[metric] if metric == "exploitability" else record[metric]["mean_reward"]


def summarize(runs: list[dict], stage: str = "selected") -> dict:
    if not runs:
        raise ValueError("At least one run is required")
    if stage not in ("selected", "final"):
        raise ValueError("stage must be selected or final")
    summary = {}
    for metric in METRICS:
        initial = [_measure(run["initial"], metric) for run in runs]
        selected = [_measure(run[stage], metric) for run in runs]
        differences = [b - a for a, b in zip(initial, selected)]
        summary[metric] = {
            "initial_mean": statistics.mean(initial),
            "initial_sd": statistics.stdev(initial) if len(initial) > 1 else 0.0,
            "selected_mean": statistics.mean(selected),
            "selected_sd": statistics.stdev(selected) if len(selected) > 1 else 0.0,
            "difference_mean": statistics.mean(differences),
            "difference_sd": statistics.stdev(differences) if len(differences) > 1 else 0.0,
            "difference_min": min(differences), "difference_max": max(differences),
            "selected_better_count": sum((b < a if metric == "exploitability" else b > a)
                                         for a, b in zip(initial, selected)),
        }
    return summary


def write_report(result: dict, output: Path):
    runs, summary, final_summary = result["runs"], result["summary"], result["final_summary"]
    episodes = result["settings"]["episodes_per_stage"]
    lines = [f"# Kuhn DQN: {len(runs)}-seed benchmark", "",
             f"Each run trained a DQN for {episodes:,} hands against random play, then "
             f"for {episodes:,} additional self-play hands. The self-play checkpoint "
             "was selected by the predeclared worst-case, random-payoff, "
             "initial-payoff tie-break rule. All payoffs below enumerate the "
             "full Kuhn tree, so there is no hand-sampling error. Variation "
             "across rows reflects different training seeds.", "",
             "Exploitability is the mean loss relative to Kuhn's seat-specific "
             "game values when a best responder adapts to the agent. "
             "Lower is better; zero is equilibrium.", "",
             "## Selected self-play checkpoint", "",
             "| Seed | Selected step | Random initial → selected | "
             "Equilibrium initial → selected | CFR initial → selected | "
             "Exploitability initial → selected |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        def pair(metric):
            return f"{_measure(run['initial'], metric):+.3f} → {_measure(run['selected'], metric):+.3f}"
        lines.append(f"| {run['seed']} | {run['selected_step']:,} | {pair('vs_random')} | "
                     f"{pair('vs_equilibrium')} | {pair('vs_cfr')} | {pair('exploitability')} |")
    def aggregate_table(values_by_metric, stage):
        lines.extend(["", f"| Metric | Initial mean ± seed SD | {stage.title()} mean ± seed SD | "
                      "Mean paired change | Improves in |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for metric, values in values_by_metric.items():
            lines.append(f"| {metric} | {values['initial_mean']:+.4f} ± {values['initial_sd']:.4f} | "
                         f"{values['selected_mean']:+.4f} ± {values['selected_sd']:.4f} | "
                         f"{values['difference_mean']:+.4f} | "
                         f"{values['selected_better_count']}/{len(runs)} |")
    aggregate_table(summary, "selected")
    lines.extend(["", "## Fixed final checkpoint", "",
                  f"Every final checkpoint is taken after exactly {episodes:,} additional "
                  "self-play hands. No checkpoint selection is applied here.", "",
                  "| Seed | Random initial → final | Equilibrium initial → final | "
                  "CFR initial → final | Exploitability initial → final |",
                  "| ---: | ---: | ---: | ---: | ---: |"])
    for run in runs:
        def pair(metric):
            return f"{_measure(run['initial'], metric):+.3f} → {_measure(run['final'], metric):+.3f}"
        lines.append(f"| {run['seed']} | {pair('vs_random')} | {pair('vs_equilibrium')} | "
                     f"{pair('vs_cfr')} | {pair('exploitability')} |")
    aggregate_table(final_summary, "final")
    lines.extend(["", "A positive change means more chips for the first three metrics. "
                  "For exploitability, a negative change is an improvement. "
                  "The selected snapshots were chosen using best-response and "
                  "random-play results, so those gains are in-sample selection "
                  "outcomes; the fixed final checkpoints give a separate view. "
                  "Equilibrium and CFR are fixed comparison policies. A zero "
                  "seat-balanced payoff against equilibrium does not imply an "
                  "unexploitable strategy: gains in one seat can cancel losses "
                  "in the other, and best response tests a different opponent. "
                  f"{len(runs)} seeds show variability but do not establish broad "
                  "generalization beyond Kuhn or this training setup.", "",
                  "See `summary.json` for per-seat values and all checkpoint paths.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_csv(runs: list[dict], output: Path):
    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "stage", "selected_step", "checkpoint",
                         "vs_random_seat0", "vs_random_seat1", "vs_random_mean",
                         "vs_equilibrium_seat0", "vs_equilibrium_seat1", "vs_equilibrium_mean",
                         "vs_cfr_seat0", "vs_cfr_seat1", "vs_cfr_mean",
                         "worst_seat0", "worst_seat1", "exploitability"])
        for run in runs:
            for stage in ("initial", "selected", "final"):
                item = run[stage]
                writer.writerow([run["seed"], stage, run["selected_step"], item["checkpoint"],
                                 *item["vs_random"]["by_seat"], item["vs_random"]["mean_reward"],
                                 *item["vs_equilibrium"]["by_seat"],
                                 item["vs_equilibrium"]["mean_reward"],
                                 *item["vs_cfr"]["by_seat"], item["vs_cfr"]["mean_reward"],
                                 *item["worst_case_by_seat"], item["exploitability"]])


def plot_runs(runs: list[dict], output: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    titles = {"vs_random": "Vs random", "vs_equilibrium": "Vs published equilibrium",
              "vs_cfr": "Vs learned CFR", "exploitability": "Exploitability (lower is better)"}
    for ax, metric in zip(axes.flat, METRICS):
        for run in runs:
            x = run["seed"]
            values = [_measure(run[stage], metric)
                      for stage in ("initial", "selected", "final")]
            ax.plot([x - 0.18, x, x + 0.18], values, color="gray", linewidth=1)
            for offset, value, color in zip((-0.18, 0, 0.18), values,
                                            ("tab:blue", "tab:orange", "tab:green")):
                ax.scatter(x + offset, value, color=color, zorder=2)
        ax.set_title(titles[metric])
        ax.axhline(0, color="lightgray", linewidth=1)
        ax.set_ylabel("Net chips / hand" if metric != "exploitability" else "Chips / hand")
    axes[1, 0].set_xlabel("Seed (left: initial, center: selected, right: final)")
    axes[1, 1].set_xlabel("Seed (left: initial, center: selected, right: final)")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def run_benchmark(*, seeds: list[int] | tuple[int, ...] = (42, 43, 44, 45, 46),
                  episodes: int = 30_000, snapshot_every: int = 5_000,
                  eval_games_per_seat: int = 5_000,
                  batch_size: int = 64, warmup: int = 256, capacity: int = 10_000,
                  cfr_checkpoint: Path = Path("checkpoints/cfr/agent_20000.json"),
                  output: Path = Path("results/multi_seed"),
                  checkpoint_root: Path = Path("checkpoints/multi_seed"),
                  reuse_legacy_seed42: bool = True) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one unique seed")
    if episodes < 1 or snapshot_every < 1 or eval_games_per_seat < 2:
        raise ValueError("Invalid episode or evaluation count")
    if not cfr_checkpoint.is_file():
        raise FileNotFoundError(cfr_checkpoint)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    reference, cfr = EquilibriumAgent(), CFRAgent.load(cfr_checkpoint)
    runs = []
    for seed in seeds:
        legacy = (reuse_legacy_seed42 and seed == 42 and episodes == 30_000
                  and snapshot_every == 5_000 and eval_games_per_seat == 5_000
                  and batch_size == 64 and warmup == 256 and capacity == 10_000)
        if legacy:
            dqn_output = Path("results/dqn_seed42")
            dqn_checkpoints = Path("checkpoints/dqn_seed42")
            sp_output = Path("results/self_play_seed43")
            sp_checkpoints = Path("checkpoints/self_play_seed43")
        else:
            dqn_output = output / f"seed_{seed}" / "dqn"
            dqn_checkpoints = checkpoint_root / f"seed_{seed}" / "dqn"
            sp_output = output / f"seed_{seed}" / "self_play"
            sp_checkpoints = checkpoint_root / f"seed_{seed}" / "self_play"
        initial_path = dqn_checkpoints / f"agent_{episodes}.pt"
        dqn_report = _valid_report(
            dqn_output / "metrics.json",
            {"seed": seed, "episodes": episodes, "eval_every": snapshot_every,
             "eval_games_per_seat": eval_games_per_seat, "batch_size": batch_size,
             "warmup": warmup, "capacity": capacity}, initial_path)
        reused_dqn = dqn_report is not None
        if dqn_report is None:
            print(f"Training random-opponent DQN, seed {seed}", flush=True)
            dqn_report = train_dqn(episodes=episodes, seed=seed,
                                   eval_every=snapshot_every,
                                   eval_games_per_seat=eval_games_per_seat,
                                   batch_size=batch_size, warmup=warmup,
                                   capacity=capacity, output=dqn_output,
                                   checkpoint_dir=dqn_checkpoints)
        else:
            print(f"Reusing completed random-opponent DQN, seed {seed}", flush=True)
        sp_final_path = sp_checkpoints / f"agent_{episodes}.pt"
        sp_report = _valid_report(
            sp_output / "metrics.json",
            {"seed": seed + 1, "episodes": episodes,
             "snapshot_every": snapshot_every,
             "random_fraction_after_first_snapshot": 0.2,
             "batch_size": batch_size, "warmup": warmup, "capacity": capacity,
             "initial_checkpoint": str(initial_path)},
            sp_final_path, needs_selection=True)
        reused_sp = sp_report is not None
        if sp_report is None:
            print(f"Training self-play DQN, seed {seed + 1}", flush=True)
            sp_report = train_self_play(initial_checkpoint=initial_path,
                                        episodes=episodes, seed=seed + 1,
                                        snapshot_every=snapshot_every,
                                        batch_size=batch_size, warmup=warmup,
                                        capacity=capacity, output=sp_output,
                                        checkpoint_dir=sp_checkpoints)
        else:
            print(f"Reusing completed self-play DQN, seed {seed + 1}", flush=True)
        selected_path = Path(sp_report["selected_checkpoint"]["checkpoint"])
        initial_evaluation = _evaluate(initial_path, reference, cfr)
        selected_evaluation = _evaluate(selected_path, reference, cfr)
        final_evaluation = (selected_evaluation if selected_path == sp_final_path else
                            _evaluate(sp_final_path, reference, cfr))
        row = {"seed": seed, "self_play_seed": seed + 1,
               "reused_previous_run": bool(legacy and reused_dqn and reused_sp),
               "selected_step": sp_report["selected_checkpoint"]["episode"],
               "initial": initial_evaluation,
               "selected": selected_evaluation,
               "final": final_evaluation}
        runs.append(row)
        interim = {"settings": {"seeds": list(seeds), "episodes_per_stage": episodes,
                                "snapshot_every": snapshot_every,
                                "eval_games_per_seat": eval_games_per_seat,
                                "batch_size": batch_size, "warmup": warmup,
                                "capacity": capacity, "cfr_checkpoint": str(cfr_checkpoint)},
                   "runs": runs}
        (output / "progress.json").write_text(json.dumps(interim, indent=2) + "\n",
                                               encoding="utf-8")
        print(f"Completed seed {seed}: random "
              f"{_measure(row['initial'], 'vs_random'):+.3f} to "
              f"{_measure(row['selected'], 'vs_random'):+.3f}, "
              f"exploitability {_measure(row['initial'], 'exploitability'):.3f} to "
              f"{_measure(row['selected'], 'exploitability'):.3f}", flush=True)
    result = {"settings": interim["settings"], "runs": runs,
              "summary": summarize(runs), "final_summary": summarize(runs, "final")}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_csv(runs, output)
    write_report(result, output)
    plot_runs(runs, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--snapshot-every", type=int, default=5_000)
    parser.add_argument("--output", type=Path, default=Path("results/multi_seed"))
    parser.add_argument("--checkpoint-root", type=Path,
                        default=Path("checkpoints/multi_seed"))
    parser.add_argument("--cfr-checkpoint", type=Path,
                        default=Path("checkpoints/cfr/agent_20000.json"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    run_benchmark(seeds=list(range(args.start_seed, args.start_seed + args.runs)),
                  episodes=args.episodes, snapshot_every=args.snapshot_every,
                  cfr_checkpoint=args.cfr_checkpoint, output=args.output,
                  checkpoint_root=args.checkpoint_root)


if __name__ == "__main__":
    main()
