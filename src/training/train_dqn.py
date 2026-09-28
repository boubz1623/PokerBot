"""Train a small DQN against a fixed uniform-random opponent."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent, DQNConfig
from src.agents.random_agent import RandomAgent
from src.env.kuhn_poker import KuhnPoker
from src.evaluation.evaluate import evaluate, exact_vs_random
from src.rl.replay_buffer import ReplayBuffer
from src.training.transitions import advance_opponent, learner_step


def epsilon_at(episode: int, decay_episodes: int) -> float:
    """Linearly decay from 1.0 to 0.05, then retain some exploration."""
    return 1.0 - 0.95 * min(max(episode - 1, 0) / max(decay_episodes, 1), 1.0)


def plot_metrics(rows: list[dict], path: Path):
    episodes = [r["episode"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    training = [r for r in rows if r["training_mean_reward"] is not None]
    axes[0].plot([r["episode"] for r in training],
                 [r["training_mean_reward"] for r in training], label="Training (exploration on)")
    axes[0].set_ylabel("Net chips / hand")
    axes[0].legend()
    means = np.array([r["evaluation"]["mean_reward"] for r in rows])
    lower = np.array([r["evaluation"]["ci95"][0] for r in rows])
    upper = np.array([r["evaluation"]["ci95"][1] for r in rows])
    axes[1].plot(episodes, means, label="Sampled greedy evaluation")
    axes[1].fill_between(episodes, lower, upper, alpha=0.2, label="Approx. 95% interval")
    axes[1].plot(episodes, [r["exact_vs_random"]["mean_reward"] for r in rows],
                 linestyle="--", label="Exact vs random")
    axes[1].axhline(0, color="gray", linewidth=1, label="Random baseline (both seats)")
    axes[1].set_ylabel("Net chips / hand")
    axes[1].legend()
    axes[2].plot(episodes, [r["epsilon"] for r in rows])
    axes[2].set_ylabel("Epsilon")
    axes[2].set_xlabel("Training hands")
    fig.suptitle("Kuhn DQN against random — equal seat weighting")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(*, episodes: int = 30_000, seed: int = 42,
          eval_every: int = 5_000, eval_games_per_seat: int = 5_000,
          batch_size: int = 64, warmup: int = 256, capacity: int = 10_000,
          output: Path = Path("results/dqn_seed42"),
          checkpoint_dir: Path = Path("checkpoints/dqn_seed42")) -> dict:
    if episodes < 1 or eval_every < 1 or eval_games_per_seat < 2:
        raise ValueError("Invalid episode/evaluation counts")
    if batch_size < 1 or warmup < batch_size or capacity < warmup:
        raise ValueError("Require 1 <= batch_size <= warmup <= capacity")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # Small matrix operations run faster on one CPU thread. CPU execution also
    # keeps this educational experiment easy to reproduce on a laptop.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = DQNConfig()
    agent = DQNAgent(config, seed)
    opponent = RandomAgent(seed + 1)
    env = KuhnPoker(seed + 2)
    replay = ReplayBuffer(capacity, seed + 3)
    decay_episodes = max(1, int(episodes * 0.8))
    settings = {"episodes": episodes, "seed": seed, "eval_every": eval_every,
                "eval_games_per_seat": eval_games_per_seat, "batch_size": batch_size,
                "warmup": warmup, "capacity": capacity, "epsilon_decay_episodes": decay_episodes,
                "dqn": asdict(config), "python": platform.python_version(),
                "torch": str(torch.__version__), "numpy": np.__version__,
                "matplotlib": matplotlib.__version__}
    rows = []
    window_rewards, window_losses = [], []

    def record(episode, epsilon):
        # Separate seeds mean evaluation never advances the training RNGs.
        evaluation = evaluate(agent, eval_games_per_seat, seed + 100_000 + episode)
        row = {"episode": episode, "epsilon": epsilon,
               "training_mean_reward": float(np.mean(window_rewards)) if window_rewards else None,
               "mean_loss": float(np.mean(window_losses)) if window_losses else None,
               "updates": agent.updates, "evaluation": evaluation,
               "exact_vs_random": exact_vs_random(agent)}
        rows.append(row)
        agent.save(checkpoint_dir / f"agent_{episode}.pt", episode=episode)
        report = {"settings": settings, "metrics": rows}
        (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"episode={episode:6d} epsilon={epsilon:.3f} "
              f"eval={evaluation['mean_reward']:+.4f} "
              f"exact={row['exact_vs_random']['mean_reward']:+.4f}", flush=True)
        window_rewards.clear()
        window_losses.clear()

    record(0, 1.0)
    for episode in range(1, episodes + 1):
        learner_seat = (episode - 1) % 2
        env.reset()
        advance_opponent(env, learner_seat, opponent)
        epsilon = epsilon_at(episode, decay_episodes)
        while not env.terminal:
            action = agent.act(env.observe(learner_seat), epsilon)
            replay.push(learner_step(env, learner_seat, action, opponent))
            if len(replay) >= warmup:
                window_losses.append(agent.learn(replay.sample(batch_size)))
        window_rewards.append(env.rewards[learner_seat])
        if episode % eval_every == 0 or episode == episodes:
            record(episode, epsilon)
    plot_metrics(rows, output / "learning_curves.png")
    return {"settings": settings, "metrics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--eval-games-per-seat", type=int, default=5_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    train(episodes=args.episodes, seed=args.seed, eval_every=args.eval_every,
          eval_games_per_seat=args.eval_games_per_seat,
          output=args.output or Path(f"results/dqn_seed{args.seed}"),
          checkpoint_dir=args.checkpoint_dir or Path(f"checkpoints/dqn_seed{args.seed}"))


if __name__ == "__main__":
    main()
