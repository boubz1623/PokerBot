"""Online external-sampling Deep CFR for Kuhn and fixed-limit Leduc.

Advantage networks choose traversal strategies and are retrained after each
player's traversals. A separate policy network fits sampled strategies at the
end. This is a small CPU implementation, not the paper's large-game setup.
"""

import argparse
from copy import copy
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from src.agents.advantage_network import AdvantageConfig, AdvantageModel
from src.agents.cfr_agent import CFRAgent
from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.agents.neural_policy import NeuralPolicy, PolicyConfig
from src.env.kuhn_poker import KuhnPoker
from src.env.leduc_poker import LeducPoker
from src.evaluation.kuhn_exact import DEALS as KUHN_DEALS
from src.evaluation.leduc_exact import DEALS as LEDUC_DEALS
from src.rl import encoding, leduc_encoding
from src.rl.traversal_buffer import TraversalReservoir
from src.training.train_advantage_probe import CachedNeuralPolicy
from src.training.train_mccfr import (ExternalSamplingMCCFR, make_traversal_sample,
                                      exploitability)


class DeepCFRTrainer:
    def __init__(self, *, game: str = "kuhn", seed: int = 42,
                 reservoir_capacity: int = 100_000, hidden_size: int = 64,
                 learning_rate: float = 0.001):
        if game not in ("kuhn", "leduc") or reservoir_capacity < 1:
            raise ValueError("Invalid Deep CFR game or memory capacity")
        torch.set_num_threads(1)
        self.game, self.seed = game, seed
        # Opponent-node sampling stays exactly on-policy unless a subclass
        # (currently only Hold'em) opts into off-policy exploration below.
        self.opponent_exploration = 0.0
        # VR-MCCFR-style control-variate baseline for that off-policy
        # correction (Schmid et al. 2019); 0.0 keeps the plain importance-
        # weighted estimator used when opponent_exploration was first added.
        self.baseline_learning_rate = 0.0
        self._value_baseline: dict[tuple, float] = {}
        self.encoding = encoding if game == "kuhn" else leduc_encoding
        self.environment = KuhnPoker if game == "kuhn" else LeducPoker
        self.deals = KUHN_DEALS if game == "kuhn" else LEDUC_DEALS
        self.config = AdvantageConfig(game, hidden_size, learning_rate)
        self._rng = random.Random(seed)
        self.models = {seat: AdvantageModel(self.config, seed + seat)
                       for seat in (0, 1)}
        for model in self.models.values():
            torch.nn.init.zeros_(model.network.layers[-1].weight)
            torch.nn.init.zeros_(model.network.layers[-1].bias)
        self.advantages = {seat: TraversalReservoir(reservoir_capacity,
                                                     seed + 10 + seat)
                           for seat in (0, 1)}
        self.strategy_memory = TraversalReservoir(reservoir_capacity, seed + 20)
        self._policy_cache = {}
        self.seen_keys = set()
        self.iterations = 0
        self.traversals_per_player = 0
        self.decision_visits = 0
        self.traversal_seconds = 0.0
        self.value_fitting_seconds = 0.0

    def _key(self, observation):
        if self.game == "kuhn":
            return (observation.player, observation.card, observation.history)
        return LeducCFRAgent.key(observation)

    def strategy(self, observation) -> tuple[float, ...]:
        key = self._key(observation)
        if self.game == "holdem":
            state = self.encoding.encode(observation)[None, :]
            values = self.models[observation.player].predict_batch(state)[0]
            regrets = [float(values[int(action)]) for action in observation.legal_actions]
            return self._regret_strategy(regrets)
        if key not in self._policy_cache:
            state = self.encoding.encode(observation)[None, :]
            values = self.models[observation.player].predict_batch(state)[0]
            regrets = [float(values[int(action)]) for action in observation.legal_actions]
            self._policy_cache[key] = ExternalSamplingMCCFR.regret_match(regrets)
        return self._policy_cache[key]

    def _regret_strategy(self, regrets: list[float]) -> tuple[float, ...]:
        if (self.game == "holdem" and
                self.negative_regret_fallback == "argmax" and
                max(regrets) <= 0):
            best = max(regrets)
            winners = [value == best for value in regrets]
            count = sum(winners)
            return tuple(1.0 / count if winner else 0.0 for winner in winners)
        return ExternalSamplingMCCFR.regret_match(regrets)

    def _store_advantage(self, sample):
        self.advantages[sample.seat].push(sample)

    def _sample_action(self, probabilities):
        threshold = self._rng.random()
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += probability
            if threshold < cumulative:
                return index
        return len(probabilities) - 1

    def _baseline_key(self, traverser, observation, action) -> tuple:
        # Deliberately coarse -- (traverser, betting round, action) -- rather
        # than the full information-set key: Hold'em's key space is far too
        # sparse (near-unique per hand) for a per-information-set running
        # average to ever accumulate repeat visits. This still satisfies the
        # control-variate identity below for any baseline choice; a coarser
        # baseline only reduces variance less than a finer one would, it
        # does not introduce bias.
        return (traverser, getattr(observation, "round", 0), int(action))

    def _baseline(self, traverser, observation, actions) -> list[float]:
        return [self._value_baseline.get(self._baseline_key(traverser, observation, action), 0.0)
                for action in actions]

    def _update_baseline(self, traverser, observation, action, value: float) -> None:
        baseline_key = self._baseline_key(traverser, observation, action)
        previous = self._value_baseline.get(baseline_key, 0.0)
        self._value_baseline[baseline_key] = (
            previous + self.baseline_learning_rate * (value - previous))

    def _visit(self, env, traverser: int, iteration: int) -> float:
        if env.terminal:
            return float(env.rewards[traverser])
        self.decision_visits += 1
        seat = env.current_player
        observation = env.observe(seat)
        key = self._key(observation)
        if self.game != "holdem":
            self.seen_keys.add(key)
        actions = observation.legal_actions
        probabilities = self.strategy(observation)
        if seat == traverser:
            values = []
            for action in actions:
                child = copy(env)
                child.step(action)
                values.append(self._visit(child, traverser, iteration))
            expected = sum(p * value for p, value in zip(probabilities, values))
            advantages = [value - expected for value in values]
            self._store_advantage(make_traversal_sample(
                "advantage", self.game, iteration, observation, key,
                actions, advantages))
            return expected
        self.strategy_memory.push(make_traversal_sample(
            "strategy", self.game, iteration, observation, key,
            actions, probabilities))
        if self.opponent_exploration <= 0:
            env.step(actions[self._sample_action(probabilities)])
            return self._visit(env, traverser, iteration)
        # Off-policy opponent sampling: mix in uniform exploration so lines the
        # current (often early, near-uniform) strategy rarely reaches -- such
        # as facing several raises in a row -- still generate traverser
        # training data. The recorded strategy-memory target above stays the
        # true on-policy probabilities; only the sampled branch and its
        # returned value are corrected by importance weighting, so this stays
        # an unbiased external-sampling estimator at every epsilon.
        sampling_probabilities = tuple(
            (1 - self.opponent_exploration) * probability +
            self.opponent_exploration / len(probabilities)
            for probability in probabilities)
        chosen = self._sample_action(sampling_probabilities)
        env.step(actions[chosen])
        value = self._visit(env, traverser, iteration)
        if self.baseline_learning_rate <= 0:
            return value * probabilities[chosen] / sampling_probabilities[chosen]
        # VR-MCCFR-style control-variate correction (Schmid et al. 2019):
        # subtract a baseline from the sampled value before importance
        # weighting, then add back its exact on-policy expectation. Unbiased
        # for any baseline (the baseline-dependent terms cancel in
        # expectation over the sampling distribution); a baseline correlated
        # with the true value just lowers variance versus the plain b=0
        # estimator above.
        baseline = self._baseline(traverser, observation, actions)
        correction = (probabilities[chosen] * (value - baseline[chosen]) /
                     sampling_probabilities[chosen])
        estimate = sum(p * b for p, b in zip(probabilities, baseline)) + correction
        self._update_baseline(traverser, observation, actions[chosen], value)
        return estimate

    def step(self, *, traversals_per_player: int, value_steps: int,
             batch_size: int):
        if traversals_per_player < 1 or value_steps < 1 or batch_size < 1:
            raise ValueError("Traversal and training counts must be positive")
        iteration = self.iterations + 1
        for seat in (0, 1):
            start = perf_counter()
            for _ in range(traversals_per_player):
                env = self.environment()
                env.reset(cards=self._rng.choice(self.deals))
                self._visit(env, seat, iteration)
            self.traversal_seconds += perf_counter() - start
            memory = self.advantages[seat]
            fresh = AdvantageModel(self.config, self.seed + iteration * 100 + seat)
            start = perf_counter()
            for _ in range(value_steps):
                states, masks, targets, weights = memory.sample(
                    min(batch_size, len(memory)), with_iterations=True)
                fresh.learn(states, masks, targets, weights)
            self.value_fitting_seconds += perf_counter() - start
            self.models[seat] = fresh
            self._policy_cache.clear()
        self.traversals_per_player += traversals_per_player
        self.iterations = iteration

    def fit_average_policy(self, *, steps: int, batch_size: int) -> NeuralPolicy:
        if steps < 1 or batch_size < 1:
            raise ValueError("Policy training counts must be positive")
        policy = NeuralPolicy(PolicyConfig(game=self.game,
                                          hidden_size=self.config.hidden_size,
                                          learning_rate=self.config.learning_rate),
                              seed=self.seed + 50_000)
        torch.nn.init.zeros_(policy.network.layers[-1].weight)
        torch.nn.init.zeros_(policy.network.layers[-1].bias)
        if not len(self.strategy_memory):
            return policy
        for _ in range(steps):
            states, masks, targets, weights = self.strategy_memory.sample(
                min(batch_size, len(self.strategy_memory)), with_iterations=True)
            state_tensor = torch.from_numpy(states)
            mask_tensor = torch.from_numpy(masks)
            target_tensor = torch.from_numpy(targets)
            weight_tensor = torch.from_numpy(weights)
            logits = policy.network(state_tensor).masked_fill(~mask_tensor, -torch.inf)
            probabilities = torch.softmax(logits, dim=1)
            per_sample = (((probabilities - target_tensor).square() * mask_tensor).sum(dim=1) /
                          mask_tensor.sum(dim=1))
            loss = (per_sample * weight_tensor).sum() / weight_tensor.sum()
            policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.network.parameters(), 10.0)
            policy.optimizer.step()
            policy.updates += 1
        policy.network.eval()
        return policy

    def sampled_average_agent(self, actions_by_key):
        """Tabular average of the network-driven strategy reservoir only."""
        sums = {key: [0.0] * len(actions) for key, actions in actions_by_key.items()}
        for sample in self.strategy_memory.items:
            for index, action in enumerate(actions_by_key[sample.key]):
                sums[sample.key][index] += sample.iteration * float(sample.targets[int(action)])
        policy = {}
        for key, values in sums.items():
            total = sum(values)
            policy[key] = (tuple(value / total for value in values) if total else
                           (1 / len(values),) * len(values))
        if self.game == "kuhn":
            return CFRAgent({key: probabilities[0] for key, probabilities in policy.items()})
        return LeducCFRAgent(policy)


def train_deep_cfr(*, game: str = "kuhn", iterations: int = 40,
                   traversals_per_player: int = 50, value_steps: int = 100,
                   policy_steps: int = 1_000, batch_size: int = 128,
                   reservoir_capacity: int = 100_000, seed: int = 42,
                   output: Path | None = None,
                   checkpoint_dir: Path | None = None) -> dict:
    if min(iterations, traversals_per_player, value_steps,
           policy_steps, batch_size, reservoir_capacity) < 1:
        raise ValueError("All counts and capacities must be positive")
    output = Path(output or f"results/{game}_deep_cfr_seed{seed}")
    checkpoint_dir = Path(checkpoint_dir or f"checkpoints/{game}_deep_cfr_seed{seed}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer = DeepCFRTrainer(game=game, seed=seed,
                             reservoir_capacity=reservoir_capacity)
    for iteration in range(1, iterations + 1):
        trainer.step(traversals_per_player=traversals_per_player,
                     value_steps=value_steps, batch_size=batch_size)
        if iteration % max(1, iterations // 4) == 0 or iteration == iterations:
            print(f"game={game} seed={seed} iteration={iteration}/{iterations} "
                  f"samples={trainer.strategy_memory.seen}", flush=True)
    start = perf_counter()
    policy = trainer.fit_average_policy(steps=policy_steps, batch_size=batch_size)
    policy_fitting_seconds = perf_counter() - start
    policy_path = checkpoint_dir / "average_policy.pt"
    policy.save(policy_path, hands=iterations * traversals_per_player)
    for seat, model in trainer.models.items():
        model.save(checkpoint_dir / f"advantage_seat{seat}.pt")
    neural = CachedNeuralPolicy(policy, game)
    neural_exploitability = exploitability(game, neural)

    # Same number of sampled chance/deal traversals per player. Tabular MCCFR
    # has no network fitting cost, so training times are also reported.
    tabular = ExternalSamplingMCCFR(game, seed)
    start = perf_counter()
    for _ in range(iterations * traversals_per_player):
        tabular.step()
    baseline_seconds = perf_counter() - start
    tabular_agent = tabular.average_agent()
    baseline_path = checkpoint_dir / "tabular_mccfr.json"
    tabular_agent.save(baseline_path, iterations=tabular.iterations)
    baseline_exploitability = exploitability(game, tabular_agent)
    sampled_agent = trainer.sampled_average_agent(tabular.actions)
    sampled_path = checkpoint_dir / "sampled_average.json"
    sampled_agent.save(sampled_path, iterations=iterations)
    sampled_exploitability = exploitability(game, sampled_agent)
    total_infosets = len(tabular.actions)
    strategy_infosets = len({sample.key for sample in trainer.strategy_memory.items})
    report = {
        "settings": {"game": game, "seed": seed, "iterations": iterations,
                     "traversals_per_player_per_iteration": traversals_per_player,
                     "value_steps_per_player_per_iteration": value_steps,
                     "policy_steps": policy_steps, "batch_size": batch_size,
                     "reservoir_capacity": reservoir_capacity,
                     "averaging": "iteration-weighted sampled strategy memory",
                     "baseline": "vanilla tabular MCCFR at equal traversal count"},
        "deep_cfr": {"exploitability": neural_exploitability,
                     "average_policy_checkpoint": str(policy_path),
                     "advantage_checkpoints": [str(checkpoint_dir / f"advantage_seat{seat}.pt")
                                               for seat in (0, 1)],
                     "traversals_per_player": trainer.traversals_per_player,
                     "decision_visits": trainer.decision_visits,
                     "visited_information_sets": len(trainer.seen_keys),
                     "strategy_sample_information_sets": strategy_infosets,
                     "total_information_sets": total_infosets,
                     "advantage_samples_seen": {str(seat): trainer.advantages[seat].seen
                                                for seat in (0, 1)},
                     "strategy_samples_seen": trainer.strategy_memory.seen,
                     "traversal_seconds": trainer.traversal_seconds,
                     "value_fitting_seconds": trainer.value_fitting_seconds,
                     "policy_fitting_seconds": policy_fitting_seconds},
        "sampled_average": {"exploitability": sampled_exploitability,
                            "checkpoint": str(sampled_path),
                            "strategy_sample_information_sets": strategy_infosets},
        "tabular_mccfr": {"exploitability": baseline_exploitability,
                          "checkpoint": str(baseline_path),
                          "traversals_per_player": tabular.iterations,
                          "decision_visits": tabular.decision_visits,
                          "training_seconds": baseline_seconds}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"game={game} seed={seed} neural={neural_exploitability:.6f} "
          f"sampled={sampled_exploitability:.6f} "
          f"tabular={baseline_exploitability:.6f} "
          f"traversals/player={trainer.traversals_per_player}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=("kuhn", "leduc"), default="kuhn")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--traversals-per-player", type=int, default=50)
    parser.add_argument("--value-steps", type=int, default=100)
    parser.add_argument("--policy-steps", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reservoir-capacity", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    train_deep_cfr(game=args.game, iterations=args.iterations,
                   traversals_per_player=args.traversals_per_player,
                   value_steps=args.value_steps, policy_steps=args.policy_steps,
                   batch_size=args.batch_size,
                   reservoir_capacity=args.reservoir_capacity, seed=args.seed,
                   output=args.output, checkpoint_dir=args.checkpoint_dir)


if __name__ == "__main__":
    main()
