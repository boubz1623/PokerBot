"""Reselect saved Hold'em policies with more paired validation deals."""

import argparse
import json
from pathlib import Path
from statistics import mean

from src.agents.neural_policy import NeuralPolicy
from src.evaluation.holdem_benchmark import benchmark
from src.training.train_holdem_deep_cfr import _write_json


def reselect(*, sources: tuple[Path, ...], opponent_checkpoint: Path,
             validation_pairs: int = 1000, test_pairs: int = 1000,
             validation_seed: int = 52001, test_seed: int = 92001,
             output: Path = Path("results/holdem_reselection.json")) -> dict:
    if (not sources or min(validation_pairs, test_pairs) < 1 or
            validation_seed == test_seed):
        raise ValueError("Invalid reselection settings")
    output = Path(output)
    settings = {"sources": [str(path) for path in sources],
                "opponent_checkpoint": str(opponent_checkpoint),
                "validation_pairs": validation_pairs, "test_pairs": test_pairs,
                "validation_seed": validation_seed, "test_seed": test_seed,
                "selection_opponents": ["aggressive", "hand_aware",
                                        "earlier_checkpoint"]}
    report = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {
        "settings": settings, "validation": {}, "selected": {}, "complete": False}
    if report["settings"] != settings:
        raise ValueError("Saved reselection settings differ")
    opponent_checkpoints = (Path(opponent_checkpoint),)
    for source in sources:
        campaign = json.loads((Path(source) / "summary.json").read_text(encoding="utf-8"))
        if not campaign.get("complete"):
            raise ValueError(f"Incomplete source campaign: {source}")
        for run in campaign["runs"]:
            choices = []
            for row in run["curve"]:
                checkpoint = row["policy_checkpoint"]
                if checkpoint not in report["validation"]:
                    policy = NeuralPolicy.load(checkpoint, seed=validation_seed + 1)
                    result = benchmark(policy, pairs=validation_pairs,
                                       seed=validation_seed,
                                       baselines=("aggressive", "hand_aware"),
                                       opponent_checkpoints=opponent_checkpoints)
                    report["validation"][checkpoint] = result
                    _write_json(output, report)
                    print(f"validated {checkpoint}", flush=True)
                results = report["validation"][checkpoint]["results"]
                score = min(item["net_chips_per_hand"] for item in results.values())
                choices.append((score, row["iteration"], checkpoint))
            score, iteration, checkpoint = max(choices)
            key = f"{Path(source).name}/seed{run['seed']}"
            if key not in report["selected"]:
                policy = NeuralPolicy.load(checkpoint, seed=test_seed + 1)
                held_out = benchmark(policy, pairs=test_pairs, seed=test_seed,
                                     opponent_checkpoints=opponent_checkpoints)
                report["selected"][key] = {
                    "iteration": iteration, "checkpoint": checkpoint,
                    "validation_score": score, "held_out_test": held_out}
                _write_json(output, report)
                print(f"selected {key} iteration={iteration}", flush=True)
    report["aggregate"] = {}
    for source in sources:
        prefix = Path(source).name + "/"
        runs = [entry for key, entry in report["selected"].items()
                if key.startswith(prefix)]
        opponents = runs[0]["held_out_test"]["results"]
        report["aggregate"][Path(source).name] = {
            name: mean(run["held_out_test"]["results"][name]["net_chips_per_hand"]
                       for run in runs) for name in opponents}
    report["complete"] = True
    _write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--opponent-checkpoint", type=Path, required=True)
    parser.add_argument("--validation-pairs", type=int, default=1000)
    parser.add_argument("--test-pairs", type=int, default=1000)
    parser.add_argument("--validation-seed", type=int, default=52001)
    parser.add_argument("--test-seed", type=int, default=92001)
    parser.add_argument("--output", type=Path,
                        default=Path("results/holdem_reselection.json"))
    args = vars(parser.parse_args())
    args["sources"] = tuple(args["sources"])
    report = reselect(**args)
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
