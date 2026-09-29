"""Measure average-policy imitation error on sampled training strategies."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from src.agents.neural_policy import NeuralPolicy
from src.training.train_holdem_deep_cfr import HoldemDeepCFRTrainer, _write_json


def diagnose(checkpoint_dir: Path, *, sample_count: int = 10_000,
             policy_checkpoint: Path | None = None) -> dict:
    if sample_count < 1:
        raise ValueError("Sample count must be positive")
    checkpoint_dir = Path(checkpoint_dir)
    trainer, settings = HoldemDeepCFRTrainer.load_training_state(
        checkpoint_dir / "trainer_latest.pt")
    policy_checkpoint = Path(policy_checkpoint or checkpoint_dir / "average_policy.pt")
    policy = NeuralPolicy.load(policy_checkpoint)
    memory = trainer.strategy_memory.items
    samples = random.Random(73001).sample(memory, min(sample_count, len(memory)))
    states = np.stack([sample.state for sample in samples])
    masks = np.stack([sample.legal_mask for sample in samples])
    targets = np.stack([sample.targets for sample in samples])
    weights = np.asarray([sample.iteration for sample in samples], dtype=np.float64)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(states), 1024):
            state = torch.from_numpy(states[start:start + 1024])
            mask = torch.from_numpy(masks[start:start + 1024])
            logits = policy.network(state).masked_fill(~mask, -torch.inf)
            predictions.append(torch.softmax(logits, dim=1).numpy())
    predicted = np.concatenate(predictions)
    uniform = masks / masks.sum(axis=1, keepdims=True)
    legal_count = masks.sum(axis=1)
    errors = (((predicted - targets) ** 2) * masks).sum(axis=1) / legal_count
    baseline = (((uniform - targets) ** 2) * masks).sum(axis=1) / legal_count
    streets = states[:, 208:212].argmax(axis=1)
    report = {"checkpoint_dir": str(checkpoint_dir),
              "policy_checkpoint": str(policy_checkpoint), "settings": settings,
              "samples": len(samples), "by_street": {}}
    for street in range(4):
        selected = streets == street
        if selected.any():
            report["by_street"][str(street)] = {
                "samples": int(selected.sum()),
                "weighted_mse": float(np.average(errors[selected],
                                                 weights=weights[selected])),
                "uniform_prediction_mse": float(np.average(
                    baseline[selected], weights=weights[selected]))}
    report["weighted_mse"] = float(np.average(errors, weights=weights))
    report["uniform_prediction_mse"] = float(np.average(baseline, weights=weights))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--sample-count", type=int, default=10_000)
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.checkpoint_dir, sample_count=args.sample_count,
                      policy_checkpoint=args.policy_checkpoint)
    if args.output:
        _write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
