"""Neural Fictitious Self-Play on Kuhn with a DQN best response."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent, DQNConfig
from src.agents.neural_policy import NeuralPolicy, PolicyConfig
from src.env.kuhn_poker import KuhnPoker
from src.env.leduc_poker import LeducPoker
from src.evaluation.equilibrium_benchmark import (
    exact_against_equilibrium, exact_against_random, exact_match_mixed,
    worst_case_against_policy,
)
from src.agents.cfr_agent import CFRAgent
from src.agents.equilibrium_agent import EquilibriumAgent
from src.rl.encoding import ACTION_SIZE, STATE_SIZE, encode, legal_mask
from src.rl import leduc_encoding
from src.rl.replay_buffer import ReplayBuffer, Transition
from src.rl.reservoir_buffer import ReservoirBuffer


def evaluate(policy: NeuralPolicy, cfr: CFRAgent | None = None) -> dict:
    if policy.config.game == "leduc":
        from src.evaluation.leduc_exact import best_response as leduc_best_response
        from src.evaluation.leduc_exact import exact_against_random as leduc_against_random
        worst = leduc_best_response(policy)
        return {"vs_random": leduc_against_random(policy),
                "worst_case_by_seat": worst["worst_case_by_seat"],
                "exploitability": worst["exploitability"]}
    if cfr is None:
        raise ValueError("Kuhn evaluation requires a CFR reference")
    worst = worst_case_against_policy(policy)["by_seat"]
    return {"vs_random": exact_against_random(policy),
            "vs_equilibrium": exact_against_equilibrium(policy, EquilibriumAgent()),
            "vs_cfr": exact_match_mixed(policy, cfr),
            "worst_case_by_seat": worst,
            "exploitability": -sum(worst) / 2}


def train_nfsp(*, initial_checkpoint: Path | None = None,
               cfr_checkpoint: Path | None = Path("checkpoints/cfr/agent_20000.json"),
               hands: int = 30_000, seed: int = 42, eval_every: int = 5_000,
               game: str = "kuhn",
               anticipatory: float = 0.1, batch_size: int = 64,
               warmup: int = 256, replay_capacity: int = 10_000,
               reservoir_capacity: int = 20_000, update_every: int = 4,
               output: Path | None = None, checkpoint_dir: Path | None = None) -> dict:
    if hands < 1 or eval_every < 1 or update_every < 1:
        raise ValueError("hands, eval_every and update_every must be positive")
    if game not in ("kuhn", "leduc"):
        raise ValueError("game must be kuhn or leduc")
    if not 0 < anticipatory <= 1:
        raise ValueError("anticipatory must be in (0, 1]")
    if batch_size < 1 or warmup < batch_size or replay_capacity < warmup or reservoir_capacity < warmup:
        raise ValueError("Require batch_size <= warmup <= both buffer capacities")
    if initial_checkpoint is not None and not initial_checkpoint.is_file():
        raise FileNotFoundError(initial_checkpoint)
    cfr = CFRAgent.load(cfr_checkpoint) if game == "kuhn" else None
    prefix = "nfsp" if game == "kuhn" else "leduc_nfsp"
    output = output or Path(f"results/{prefix}_seed{seed}")
    checkpoint_dir = checkpoint_dir or Path(f"checkpoints/{prefix}_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    best_response = (DQNAgent.load(initial_checkpoint, seed=seed)
                     if initial_checkpoint else DQNAgent(DQNConfig(game=game), seed=seed))
    if best_response.config.game != game:
        raise ValueError("Initial checkpoint belongs to a different game")
    best_response.online.train()
    average = NeuralPolicy(PolicyConfig(game=game), seed=seed + 1)
    # Uniform before the first best-response samples reach the reservoir.
    torch.nn.init.zeros_(average.network.layers[-1].weight)
    torch.nn.init.zeros_(average.network.layers[-1].bias)
    chooser = random.Random(seed + 2)
    env = KuhnPoker(seed + 3) if game == "kuhn" else LeducPoker(seed + 3)
    encoder = encode if game == "kuhn" else leduc_encoding.encode
    masker = legal_mask if game == "kuhn" else leduc_encoding.legal_mask
    state_size = STATE_SIZE if game == "kuhn" else leduc_encoding.STATE_SIZE
    action_size = ACTION_SIZE if game == "kuhn" else leduc_encoding.ACTION_SIZE
    replay = ReplayBuffer(replay_capacity, seed + 4)
    reservoir = ReservoirBuffer(reservoir_capacity, seed + 5)
    settings = {"algorithm_version": 2, "game": game,
                "hands": hands, "seed": seed, "eval_every": eval_every,
                "anticipatory": anticipatory, "batch_size": batch_size,
                "warmup": warmup, "replay_capacity": replay_capacity,
                "reservoir_capacity": reservoir_capacity, "update_every": update_every,
                "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
                "cfr_checkpoint": str(cfr_checkpoint) if game == "kuhn" else None,
                "dqn": asdict(best_response.config), "policy": asdict(average.config)}
    metrics = []
    counts = {"best_response_hands": 0, "average_hands": 0,
              "best_response_decisions": 0}
    dqn_losses, policy_losses = [], []

    def record(hand: int):
        policy_path = checkpoint_dir / f"policy_{hand}.pt"
        br_path = checkpoint_dir / f"best_response_{hand}.pt"
        average.save(policy_path, hands=hand)
        best_response.save(br_path, episode=hand)
        row = {"hand": hand, "policy_checkpoint": str(policy_path),
               "best_response_checkpoint": str(br_path),
               "evaluation": evaluate(average, cfr), "counts": counts.copy(),
               "replay_size": len(replay), "reservoir_size": len(reservoir),
               "reservoir_seen": reservoir.seen,
               "dqn_loss": float(np.mean(dqn_losses)) if dqn_losses else None,
               "policy_loss": float(np.mean(policy_losses)) if policy_losses else None}
        metrics.append(row)
        (output / "metrics.json").write_text(
            json.dumps({"settings": settings, "metrics": metrics}, indent=2) + "\n",
            encoding="utf-8")
        print(f"hand={hand:6d} random={row['evaluation']['vs_random']['mean_reward']:+.4f} "
              f"exploitability={row['evaluation']['exploitability']:.4f} "
              f"reservoir={len(reservoir)}", flush=True)
        dqn_losses.clear()
        policy_losses.clear()
        counts.update(best_response_hands=0, average_hands=0,
                      best_response_decisions=0)

    record(0)
    for hand in range(1, hands + 1):
        env.reset()
        mode_br = [chooser.random() < anticipatory for _ in (0, 1)]
        for mode in mode_br:
            counts["best_response_hands" if mode else "average_hands"] += 1
        pending: list[tuple[np.ndarray, int] | None] = [None, None]
        while not env.terminal:
            seat = env.current_player
            assert seat is not None
            observation = env.observe(seat)
            state, mask = encoder(observation), masker(observation)
            if mode_br[seat]:
                if pending[seat] is not None:
                    prior_state, prior_action = pending[seat]
                    replay.push(Transition(prior_state, prior_action, 0.0,
                                           state, False, mask))
                epsilon = 0.30 - 0.25 * min(hand / max(1, hands * 0.8), 1)
                action = best_response.act(observation, epsilon=epsilon)
                reservoir.push(state, mask, int(action))
                pending[seat] = (state, int(action))
                counts["best_response_decisions"] += 1
            else:
                action = average.act(observation)
            env.step(action)
        for seat in (0, 1):
            if pending[seat] is not None:
                prior_state, prior_action = pending[seat]
                replay.push(Transition(prior_state, prior_action,
                                       float(env.rewards[seat]),
                                       np.zeros(state_size, dtype=np.float32), True,
                                       np.zeros(action_size, dtype=np.bool_)))
        if hand % update_every == 0:
            if len(replay) >= warmup:
                dqn_losses.append(best_response.learn(replay.sample(batch_size)))
            if len(reservoir) >= warmup:
                states, masks, actions = reservoir.sample(batch_size)
                policy_losses.append(average.learn(states, masks, actions))
        if hand % eval_every == 0 or hand == hands:
            record(hand)
    return {"settings": settings, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--cfr-checkpoint", type=Path,
                        default=Path("checkpoints/cfr/agent_20000.json"))
    parser.add_argument("--hands", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--anticipatory", type=float, default=0.1)
    parser.add_argument("--game", choices=("kuhn", "leduc"), default="kuhn")
    args = parser.parse_args()
    train_nfsp(initial_checkpoint=args.initial_checkpoint,
               cfr_checkpoint=args.cfr_checkpoint, hands=args.hands,
               seed=args.seed, eval_every=args.eval_every,
               anticipatory=args.anticipatory, game=args.game)


if __name__ == "__main__":
    main()
