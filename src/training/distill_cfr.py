"""Supervised wiring check: can the neural policy represent a CFR mixture?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.agents.cfr_agent import CFRAgent, information_sets
from src.agents.neural_policy import NeuralPolicy
from src.env.kuhn_poker import Card, KuhnPoker
from src.evaluation.equilibrium_benchmark import exact_match_mixed, worst_case_against_policy
from src.rl.encoding import ACTION_SIZE, encode, legal_mask


def reference_batch(reference: CFRAgent) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states, masks, targets = [], [], []
    for seat, card, history in information_sets():
        other = next(candidate for candidate in Card if candidate != card)
        cards = (card, other) if seat == 0 else (other, card)
        env = KuhnPoker()
        env.reset(cards=cards)
        for action in history:
            env.step(action)
        observation = env.observe(seat)
        target = np.zeros(ACTION_SIZE, dtype=np.float32)
        for action, probability in reference.action_probabilities(observation).items():
            target[int(action)] = float(probability)
        states.append(encode(observation))
        masks.append(legal_mask(observation))
        targets.append(target)
    return np.stack(states), np.stack(masks), np.stack(targets)


def distill(*, cfr_checkpoint: Path = Path("checkpoints/cfr/agent_20000.json"),
            steps: int = 2000, seed: int = 42,
            checkpoint: Path = Path("checkpoints/cfr_distilled/policy.pt"),
            output: Path = Path("results/cfr_distilled/metrics.json")) -> dict:
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(1)
    reference = CFRAgent.load(cfr_checkpoint)
    policy = NeuralPolicy(seed=seed)
    states, masks, targets = reference_batch(reference)
    actions = targets.argmax(axis=1)
    loss = None
    for _ in range(steps):
        loss = policy.learn(states, masks, actions, targets)
    policy.save(checkpoint)
    errors = []
    for (seat, card, history), target in zip(information_sets(), targets):
        other = next(candidate for candidate in Card if candidate != card)
        env = KuhnPoker()
        env.reset(cards=(card, other) if seat == 0 else (other, card))
        for action in history:
            env.step(action)
        predicted = policy.action_probabilities(env.observe(seat))
        errors.extend(abs(float(predicted.get(action, 0)) - float(target[int(action)]))
                      for action in env.legal_actions)
    worst = worst_case_against_policy(policy)["by_seat"]
    report = {"settings": {"cfr_checkpoint": str(cfr_checkpoint), "steps": steps,
                           "seed": seed, "checkpoint": str(checkpoint)},
              "final_loss": loss, "maximum_action_probability_error": max(errors),
              "mean_action_probability_error": float(np.mean(errors)),
              "exploitability": -sum(worst) / 2,
              "vs_cfr": exact_match_mixed(policy, reference)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfr-checkpoint", type=Path,
                        default=Path("checkpoints/cfr/agent_20000.json"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(distill(cfr_checkpoint=args.cfr_checkpoint,
                             steps=args.steps, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
