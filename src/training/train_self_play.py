"""Incremental Kuhn self-play against frozen historical DQN checkpoints."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent
from src.agents.random_agent import RandomAgent
from src.env.kuhn_poker import KuhnPoker
from src.evaluation.evaluate import exact_vs_random
from src.evaluation.kuhn_exact import best_response, exact_match
from src.rl.replay_buffer import ReplayBuffer
from src.training.transitions import advance_opponent, learner_step


def epsilon_at(episode: int, decay_episodes: int) -> float:
    return 0.30 - 0.25 * min(max(episode - 1, 0) / max(decay_episodes, 1), 1.0)


def tournament(checkpoints: list[tuple[int, Path]], output: Path) -> dict:
    """Exact seat-balanced round robin, including the starting checkpoint."""
    agents = [(episode, DQNAgent.load(path)) for episode, path in checkpoints]
    matrix = [[exact_match(a, b)["mean_reward"] for _, b in agents]
              for _, a in agents]
    report = {"episodes": [episode for episode, _ in agents],
              "payoff_matrix": matrix,
              "mean_vs_other_checkpoints": [sum(row[j] for j in range(len(row)) if i != j) /
                                             max(len(row) - 1, 1)
                                             for i, row in enumerate(matrix)]}
    (output / "tournament.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def plot_metrics(rows: list[dict], output: Path):
    episodes = [r["episode"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(episodes, [r["exact_vs_random"]["mean_reward"] for r in rows],
                 marker="o", label="Vs random")
    axes[0].plot(episodes, [r["exact_vs_initial"]["mean_reward"] for r in rows],
                 marker="o", label="Vs initial checkpoint")
    axes[0].axhline(0, color="gray", linewidth=1)
    axes[0].set_ylabel("Exact net chips / hand")
    axes[0].legend()
    axes[1].plot(episodes, [r["best_response"]["mean_worst_case"] for r in rows], marker="o")
    axes[1].set_ylabel("Worst-case net chips / hand")
    axes[2].plot(episodes, [r["epsilon"] for r in rows])
    axes[2].set_ylabel("Epsilon")
    axes[2].set_xlabel("Additional training hands")
    fig.suptitle("Kuhn DQN self-play — both seats weighted equally")
    fig.tight_layout()
    fig.savefig(output / "self_play_curves.png", dpi=150)
    plt.close(fig)


def select_checkpoint(rows: list[dict], checkpoint_dir: Path) -> dict:
    """Select among trained snapshots by worst case, then fixed baselines."""
    trained = [row for row in rows if row["episode"] > 0]
    if not trained:
        raise ValueError("No trained checkpoint to select")
    winner = max(trained, key=lambda row: (
        row["best_response"]["mean_worst_case"],
        row["exact_vs_random"]["mean_reward"],
        row["exact_vs_initial"]["mean_reward"],
        -row["episode"]))
    return {"rule": "Highest seat-balanced worst-case payoff; break ties by payoff "
                    "vs random, then vs initial, then earlier episode.",
            "episode": winner["episode"],
            "checkpoint": str(checkpoint_dir / f"agent_{winner['episode']}.pt"),
            "worst_case": winner["best_response"]["mean_worst_case"],
            "vs_random": winner["exact_vs_random"]["mean_reward"],
            "vs_initial": winner["exact_vs_initial"]["mean_reward"]}


def train_self_play(*, initial_checkpoint: Path,
                    episodes: int = 30_000, seed: int = 43,
                    snapshot_every: int = 5_000, random_fraction: float = 0.20,
                    batch_size: int = 64, warmup: int = 256, capacity: int = 10_000,
                    output: Path = Path("results/self_play_seed43"),
                    checkpoint_dir: Path = Path("checkpoints/self_play_seed43")) -> dict:
    if episodes < 1 or snapshot_every < 1:
        raise ValueError("episodes and snapshot_every must be positive")
    if not 0 <= random_fraction <= 1:
        raise ValueError("random_fraction must be in [0, 1]")
    if batch_size < 1 or warmup < batch_size or capacity < warmup:
        raise ValueError("Require 1 <= batch_size <= warmup <= capacity")
    if not Path(initial_checkpoint).is_file():
        raise FileNotFoundError(initial_checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    learner = DQNAgent.load(initial_checkpoint, seed=seed)
    learner.online.train()
    initial = DQNAgent.load(initial_checkpoint, seed=seed + 1)
    opponents = [initial]
    chooser = random.Random(seed + 2)
    random_opponent = RandomAgent(seed + 3)
    env = KuhnPoker(seed + 4)
    replay = ReplayBuffer(capacity, seed + 5)
    decay_episodes = max(1, int(episodes * 0.8))
    settings = {"initial_checkpoint": str(initial_checkpoint), "episodes": episodes,
                "seed": seed, "snapshot_every": snapshot_every,
                "random_fraction_after_first_snapshot": random_fraction,
                "batch_size": batch_size, "warmup": warmup, "capacity": capacity,
                "epsilon_start": 0.30, "epsilon_end": 0.05,
                "epsilon_decay_episodes": decay_episodes,
                "dqn": asdict(learner.config), "python": platform.python_version(),
                "torch": str(torch.__version__), "numpy": np.__version__}
    rows = []
    checkpoints = []
    rewards, losses = [], []
    opponent_counts = {"random": 0, "historical": 0}

    def record(episode: int, epsilon: float):
        path = checkpoint_dir / f"agent_{episode}.pt"
        learner.save(path, episode=episode)
        checkpoints.append((episode, path))
        row = {"episode": episode, "epsilon": epsilon,
               "training_mean_reward": float(np.mean(rewards)) if rewards else None,
               "mean_loss": float(np.mean(losses)) if losses else None,
               "opponent_hands": opponent_counts.copy(), "pool_size_before_snapshot": len(opponents),
               "updates": learner.updates, "exact_vs_random": exact_vs_random(learner),
               "exact_vs_initial": exact_match(learner, initial),
               "best_response": best_response(learner)}
        rows.append(row)
        # Make the newly saved network available for the *next* interval only.
        if episode > 0 and episode < episodes:
            opponents.append(DQNAgent.load(path, seed=seed + 10 + episode))
        (output / "metrics.json").write_text(
            json.dumps({"settings": settings, "metrics": rows}, indent=2) + "\n",
            encoding="utf-8")
        print(f"episode={episode:6d} epsilon={epsilon:.3f} "
              f"random={row['exact_vs_random']['mean_reward']:+.4f} "
              f"initial={row['exact_vs_initial']['mean_reward']:+.4f} "
              f"worst={row['best_response']['mean_worst_case']:+.4f}", flush=True)
        rewards.clear()
        losses.clear()
        opponent_counts.update(random=0, historical=0)

    record(0, 0.30)
    for episode in range(1, episodes + 1):
        seat = (episode - 1) % 2
        # The first interval is solely against the starting frozen checkpoint.
        use_random = episode > snapshot_every and chooser.random() < random_fraction
        opponent = random_opponent if use_random else chooser.choice(opponents)
        opponent_counts["random" if use_random else "historical"] += 1
        env.reset()
        advance_opponent(env, seat, opponent)
        epsilon = epsilon_at(episode, decay_episodes)
        while not env.terminal:
            action = learner.act(env.observe(seat), epsilon=epsilon)
            replay.push(learner_step(env, seat, action, opponent))
            if len(replay) >= warmup:
                losses.append(learner.learn(replay.sample(batch_size)))
        rewards.append(env.rewards[seat])
        if episode % snapshot_every == 0 or episode == episodes:
            record(episode, epsilon)
    report = {"settings": settings, "metrics": rows,
              "tournament": tournament(checkpoints, output),
              "selected_checkpoint": select_checkpoint(rows, checkpoint_dir)}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_metrics(rows, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path,
                        default=Path("checkpoints/dqn_seed42/agent_30000.pt"))
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--snapshot-every", type=int, default=5_000)
    parser.add_argument("--random-fraction", type=float, default=0.20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    train_self_play(initial_checkpoint=args.initial_checkpoint,
                    episodes=args.episodes, seed=args.seed,
                    snapshot_every=args.snapshot_every,
                    random_fraction=args.random_fraction,
                    output=args.output or Path(f"results/self_play_seed{args.seed}"),
                    checkpoint_dir=args.checkpoint_dir or Path(f"checkpoints/self_play_seed{args.seed}"))


if __name__ == "__main__":
    main()
