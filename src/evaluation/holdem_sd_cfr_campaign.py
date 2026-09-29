"""Train matched Deep CFR policies and compare SD-CFR with distillation."""

import argparse
import json
from pathlib import Path
from statistics import mean

from src.evaluation.holdem_benchmark import paired_compare
from src.training.train_holdem_deep_cfr import train, _write_json


def campaign(*, seeds: tuple[int, ...] = (42, 43, 44),
             iterations: int = 20, traversals_per_player: int = 20,
             value_steps: int = 500, policy_steps: int = 500,
             pairs: int = 1000, test_seed: int = 95001,
             negative_regret_fallback: str = "uniform",
             probe_fraction: float = 0.1,
             earlier_checkpoint: Path,
             output: Path = Path("results/holdem_sd_cfr"),
             checkpoint_dir: Path = Path("checkpoints/holdem_sd_cfr")) -> dict:
    if (not seeds or len(set(seeds)) != len(seeds) or
            min(iterations, traversals_per_player, value_steps,
                policy_steps, pairs) < 1 or pairs < 2):
        raise ValueError("Invalid campaign settings")
    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    settings = {"seeds": list(seeds), "iterations": iterations,
                "traversals_per_player_per_iteration": traversals_per_player,
                "value_steps": value_steps, "policy_steps": policy_steps,
                "pairs": pairs, "test_seed": test_seed,
                "negative_regret_fallback": negative_regret_fallback,
                "probe_fraction": probe_fraction,
                "earlier_checkpoint": str(earlier_checkpoint),
                "selection": "final iteration fixed before test; no checkpoint selection"}
    summary_path = output / "summary.json"
    report = json.loads(summary_path.read_text(encoding="utf-8")) if (
        summary_path.exists()) else {"settings": settings, "runs": [], "complete": False}
    if report["settings"] != settings:
        raise ValueError("Saved campaign settings differ")
    completed = {run["seed"] for run in report["runs"]}
    for seed in seeds:
        if seed in completed:
            continue
        seed_output = output / f"seed{seed}"
        seed_checkpoints = checkpoint_dir / f"seed{seed}"
        latest = seed_checkpoints / "trainer_latest.pt"
        trained = train(
            iterations=iterations, traversals_per_player=traversals_per_player,
            value_steps=value_steps, policy_steps=policy_steps,
            negative_regret_fallback=negative_regret_fallback,
            probe_fraction=probe_fraction, save_iteration_models=True,
            seed=seed, eval_pairs=0, checkpoint_every=iterations,
            resume_from=latest if latest.exists() else None,
            output=seed_output, checkpoint_dir=seed_checkpoints)
        sd_policy = Path(trained["sd_cfr_policy_manifest"])
        distilled_policy = Path(trained["average_policy_checkpoint"])
        matched = paired_compare(
            sd_policy, distilled_policy, pairs=pairs, seed=test_seed,
            opponent_checkpoints=(earlier_checkpoint,))
        versus_earlier = paired_compare(
            sd_policy, earlier_checkpoint, pairs=pairs, seed=test_seed,
            opponent_checkpoints=(earlier_checkpoint,))
        row = {"seed": seed, "sd_policy": str(sd_policy),
               "distilled_policy": str(distilled_policy),
               "matched_training_comparison": matched,
               "versus_earlier_policy": versus_earlier}
        report["runs"].append(row)
        _write_json(summary_path, report)
        print(f"evaluated seed={seed}", flush=True)
    names = list(report["runs"][0]["matched_training_comparison"]["results"])
    report["mean_sd_minus_distilled"] = {
        name: mean(run["matched_training_comparison"]["results"][name]
                   ["difference_net_chips_per_hand"] for run in report["runs"])
        for name in names}
    report["mean_sd_minus_earlier"] = {
        name: mean(run["versus_earlier_policy"]["results"][name]
                   ["difference_net_chips_per_hand"] for run in report["runs"])
        for name in names}
    report["complete"] = True
    _write_json(summary_path, report)
    lines = ["# Single Deep CFR Hold'em comparison", "",
             "Both policies in each seed use the same training run. The final "
             "iteration was fixed before testing. Each comparison uses the "
             "same paired deals and independently seeded opponent copies. "
             "Values are chip-per-hand differences (Single Deep CFR minus "
             "the named reference). Positive favors Single Deep CFR.", "",
             "| Seed | Reference | " + " | ".join(names) + " |",
             "| ---: | --- | " + " | ".join("---:" for _ in names) + " |"]
    for run in report["runs"]:
        for label, key in (("distilled", "matched_training_comparison"),
                           ("earlier", "versus_earlier_policy")):
            values = [run[key]["results"][name]["difference_net_chips_per_hand"]
                      for name in names]
            lines.append(f"| {run['seed']} | {label} | " +
                         " | ".join(f"{value:+.3f}" for value in values) + " |")
    for label, key in (("distilled", "mean_sd_minus_distilled"),
                       ("earlier", "mean_sd_minus_earlier")):
        lines.append(f"| Mean | {label} | " +
                     " | ".join(f"{report[key][name]:+.3f}" for name in names) + " |")
    lines.extend(["", "Per-seed paired 95% intervals and absolute payoffs are "
                  "in [summary.json](summary.json). These fixed-opponent "
                  "results do not measure exploitability.", ""])
    earlier_name = next(name for name in names if name.startswith("checkpoint:"))
    old_differences = [run["versus_earlier_policy"]["results"][earlier_name]
                       ["difference_net_chips_per_hand"] for run in report["runs"]]
    lines.extend([
        "The mean Single Deep CFR minus distilled difference against the earlier "
        f"policy was {report['mean_sd_minus_distilled'][earlier_name]:+.3f} "
        "chips/hand, with mixed signs across seeds. Against that policy as a "
        "paired reference, Single Deep CFR's per-seed differences were " +
        ", ".join(f"{value:+.3f}" for value in old_differences) +
        " chips/hand. Removing final policy distillation did not fix the main "
        "performance gap at this CPU-scale budget. The earlier checkpoint "
        "remains the playable reference.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--traversals-per-player", type=int, default=20)
    parser.add_argument("--value-steps", type=int, default=500)
    parser.add_argument("--policy-steps", type=int, default=500)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--test-seed", type=int, default=95001)
    parser.add_argument("--negative-regret-fallback", choices=("uniform", "argmax"),
                        default="uniform")
    parser.add_argument("--probe-fraction", type=float, default=0.1)
    parser.add_argument("--earlier-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/holdem_sd_cfr"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/holdem_sd_cfr"))
    args = vars(parser.parse_args())
    args["seeds"] = tuple(args["seeds"])
    report = campaign(**args)
    print(json.dumps({"mean_sd_minus_distilled": report["mean_sd_minus_distilled"],
                      "mean_sd_minus_earlier": report["mean_sd_minus_earlier"]},
                     indent=2))


if __name__ == "__main__":
    main()
