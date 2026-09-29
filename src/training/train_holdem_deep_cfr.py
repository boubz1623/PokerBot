"""CPU-scale external-sampling Deep CFR for heads-up fixed-limit Hold'em.

This samples deals and opponent actions, expands the traverser's actions,
re-fits seat-specific advantage networks, then fits an average policy.
Full Hold'em requires much larger compute for competitive play.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from io import BytesIO
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from src.agents.advantage_network import AdvantageConfig, AdvantageModel
from src.agents.sd_cfr_policy import write_manifest
from src.env.holdem_poker import DECK, HoldemPoker
from src.evaluation.holdem_benchmark import benchmark
from src.rl import holdem_encoding
from src.rl.traversal_buffer import TraversalReservoir
from src.training.train_deep_cfr import DeepCFRTrainer
from src.training.train_mccfr import TraversalSample


def _pack_reservoir(memory: TraversalReservoir) -> dict:
    samples = memory.items
    stream = BytesIO()
    np.savez_compressed(
        stream,
        states=np.stack([item.state for item in samples]) if samples else
        np.empty((0, holdem_encoding.STATE_SIZE), dtype=np.float32),
        masks=np.stack([item.legal_mask for item in samples]) if samples else
        np.empty((0, holdem_encoding.ACTION_SIZE), dtype=np.bool_),
        targets=np.stack([item.targets for item in samples]) if samples else
        np.empty((0, holdem_encoding.ACTION_SIZE), dtype=np.float32),
        iterations=np.asarray([item.iteration for item in samples], dtype=np.int32),
        seats=np.asarray([item.seat for item in samples], dtype=np.uint8),
    )
    return {"capacity": memory.capacity, "seen": memory.seen,
            "rng_state": memory._rng.getstate(), "samples": stream.getvalue()}


def _unpack_reservoir(saved: dict, kind: str) -> TraversalReservoir:
    memory = TraversalReservoir(saved["capacity"])
    with np.load(BytesIO(saved["samples"]), allow_pickle=False) as data:
        memory.items = [TraversalSample(kind, "holdem", int(iteration), int(seat), (),
                                        state.copy(), mask.copy(), target.copy())
                        for state, mask, target, iteration, seat in zip(
                            data["states"], data["masks"], data["targets"],
                            data["iterations"], data["seats"]) ]
    if len(memory.items) > memory.capacity or saved["seen"] < len(memory.items):
        raise ValueError("Invalid saved reservoir")
    memory.seen = saved["seen"]
    memory._rng.setstate(saved["rng_state"])
    return memory


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True)
class _WorkerTask:
    """Everything a traversal worker process needs, independent of the live
    trainer object (which is not cheaply picklable: live torch optimizers,
    RNG state, etc.). Plain data only, so this survives being sent to a
    worker process under any multiprocessing start method."""
    seed: int
    seat: int
    iteration: int
    count: int
    hidden_size: int
    learning_rate: float
    negative_regret_fallback: str
    probe_fraction: float
    opponent_exploration: float
    baseline_learning_rate: float
    value_baseline: dict = field(default_factory=dict)
    model_states: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _WorkerResult:
    advantages: list
    advantage_probes: list
    strategy_samples: list
    decision_visits: int
    value_baseline: dict


def _run_traversal_worker(task: _WorkerTask) -> _WorkerResult:
    """Runs in a worker process: build a throwaway trainer with the current
    model weights, traverse `task.count` hands for `task.seat`, and return
    the raw collected samples for the main process to merge into its own
    reservoirs. Must stay a module-level function (not a closure or method)
    so it can be pickled for ProcessPoolExecutor under every start method,
    including Windows' default 'spawn'.

    The temporary trainer's own reservoir capacity is set generously large
    relative to `task.count` purely so nothing gets evicted by *this*
    reservoir's own sampling before the raw items are handed back --
    the main process's reservoirs (already sized by the caller) do the
    real, correct reservoir sampling once these items are pushed into them.
    """
    trainer = HoldemDeepCFRTrainer(
        seed=task.seed, reservoir_capacity=max(task.count * 500, 5000),
        hidden_size=task.hidden_size, learning_rate=task.learning_rate,
        negative_regret_fallback=task.negative_regret_fallback,
        probe_fraction=task.probe_fraction,
        opponent_exploration=task.opponent_exploration,
        baseline_learning_rate=task.baseline_learning_rate)
    for seat, state in task.model_states.items():
        trainer.models[seat].network.load_state_dict(state)
    trainer._value_baseline = dict(task.value_baseline)
    trainer._traverse_seat(task.seat, task.iteration, task.count)
    return _WorkerResult(
        advantages=list(trainer.advantages[task.seat].items),
        advantage_probes=list(trainer.advantage_probes[task.seat].items),
        strategy_samples=list(trainer.strategy_memory.items),
        decision_visits=trainer.decision_visits,
        value_baseline=trainer._value_baseline)


class HoldemDeepCFRTrainer(DeepCFRTrainer):
    def __init__(self, *, seed: int = 42, reservoir_capacity: int = 100_000,
                 hidden_size: int = 128, learning_rate: float = 0.001,
                 negative_regret_fallback: str = "uniform",
                 probe_fraction: float = 0.1,
                 opponent_exploration: float = 0.0,
                 baseline_learning_rate: float = 0.0,
                 stratify_advantage_by_street: bool = False,
                 workers: int = 1):
        if (reservoir_capacity < 1 or hidden_size < 1 or learning_rate <= 0 or
                negative_regret_fallback not in ("uniform", "argmax") or
                not 0 <= probe_fraction < 1 or not 0 <= opponent_exploration < 1 or
                not 0 <= baseline_learning_rate <= 1 or workers < 1):
            raise ValueError("Invalid trainer settings")
        torch.set_num_threads(1)
        self.game, self.seed = "holdem", seed
        self.negative_regret_fallback = negative_regret_fallback
        self.probe_fraction = probe_fraction
        self.opponent_exploration = opponent_exploration
        self.baseline_learning_rate = baseline_learning_rate
        self._value_baseline = {}
        self.stratify_advantage_by_street = stratify_advantage_by_street
        # Pure performance knob: how many traversals get computed does not
        # depend on it, only how they are distributed and (for workers > 1)
        # which independent RNG streams produce them. Not part of resume
        # equality checks or the saved training state -- safe to change
        # between runs/resumes without invalidating anything.
        self.workers = workers
        self._probe_rng = random.Random(seed + 30)
        self.encoding = holdem_encoding
        self.environment = HoldemPoker
        self.config = AdvantageConfig("holdem", hidden_size, learning_rate)
        self._rng = random.Random(seed)
        self.models = {seat: AdvantageModel(self.config, seed + seat)
                       for seat in (0, 1)}
        for model in self.models.values():
            torch.nn.init.zeros_(model.network.layers[-1].weight)
            torch.nn.init.zeros_(model.network.layers[-1].bias)
        self.advantages = {seat: TraversalReservoir(reservoir_capacity, seed + 10 + seat)
                           for seat in (0, 1)}
        self.advantage_probes = {
            seat: TraversalReservoir(max(1, reservoir_capacity // 10), seed + 40 + seat)
            for seat in (0, 1)}
        self.strategy_memory = TraversalReservoir(reservoir_capacity, seed + 20)
        self._policy_cache = {}
        self.seen_keys = set()
        self.iterations = self.traversals_per_player = self.decision_visits = 0
        self.traversal_seconds = self.value_fitting_seconds = 0.0

    def _key(self, observation):
        return (observation.player, observation.hole_cards,
                observation.community_cards, observation.button,
                observation.history)

    def _store_advantage(self, sample):
        if self._probe_rng.random() < self.probe_fraction:
            self.advantage_probes[sample.seat].push(sample)
        else:
            self.advantages[sample.seat].push(sample)

    def advantage_diagnostics(self) -> dict:
        """Evaluate held-out traversal targets, never used for model fitting."""
        result = {}
        for seat in (0, 1):
            items = self.advantage_probes[seat].items
            if not items:
                result[str(seat)] = {}
                continue
            states = np.stack([item.state for item in items])
            masks = np.stack([item.legal_mask for item in items])
            targets = np.stack([item.targets for item in items])
            predictions = np.concatenate([
                self.models[seat].predict_batch(batch)
                for batch in np.array_split(states, max(1, (len(states) + 1023) // 1024))
            ])
            streets = states[:, 208:212].argmax(axis=1)
            for street in range(4):
                chosen = streets == street
                if not chosen.any():
                    continue
                legal = masks[chosen]
                true = targets[chosen]
                predicted = predictions[chosen]
                squared_error = ((predicted - true) ** 2 * legal).sum(axis=1) / legal.sum(axis=1)
                zero_error = (true ** 2 * legal).sum(axis=1) / legal.sum(axis=1)
                true_best = np.argmax(np.where(legal, true, -np.inf), axis=1)
                predicted_best = np.argmax(np.where(legal, predicted, -np.inf), axis=1)
                result.setdefault(str(seat), {})[str(street)] = {
                    "samples": int(chosen.sum()),
                    "mean_squared_error": float(squared_error.mean()),
                    "zero_prediction_mse": float(zero_error.mean()),
                    "best_action_accuracy": float((true_best == predicted_best).mean()),
                }
        return result

    def _traverse_seat(self, seat: int, iteration: int, count: int) -> None:
        """Run `count` sequential traversals for `seat`, in this process."""
        for _ in range(count):
            env = HoldemPoker()
            env.reset(cards=tuple(self._rng.sample(DECK, 9)),
                      button=self._rng.randrange(2))
            self._visit(env, seat, iteration)

    def _merge_worker_result(self, seat: int, result: _WorkerResult) -> None:
        for item in result.advantages:
            self.advantages[seat].push(item)
        for item in result.advantage_probes:
            self.advantage_probes[seat].push(item)
        for item in result.strategy_samples:
            self.strategy_memory.push(item)
        self.decision_visits += result.decision_visits
        for key, value in result.value_baseline.items():
            # Averaging independent workers' EMA-updated baselines is an
            # approximation, not the same number sequential updates would
            # produce -- acceptable here since baseline_learning_rate and
            # workers > 1 together is not the combination this project's
            # results support prioritizing (see the exploitability
            # comparison in results/holdem_coverage_scaling_report.md).
            self._value_baseline[key] = (
                value if key not in self._value_baseline
                else (self._value_baseline[key] + value) / 2)

    def _parallel_traverse(self, seat: int, iteration: int, total: int) -> None:
        base, extra = divmod(total, self.workers)
        counts = [base + (1 if index < extra else 0) for index in range(self.workers)]
        model_states = {worker_seat: {key: tensor.clone()
                                      for key, tensor in model.network.state_dict().items()}
                        for worker_seat, model in self.models.items()}
        tasks = [_WorkerTask(
            seed=self._rng.randrange(2 ** 31), seat=seat, iteration=iteration,
            count=count, hidden_size=self.config.hidden_size,
            learning_rate=self.config.learning_rate,
            negative_regret_fallback=self.negative_regret_fallback,
            probe_fraction=self.probe_fraction,
            opponent_exploration=self.opponent_exploration,
            baseline_learning_rate=self.baseline_learning_rate,
            value_baseline=dict(self._value_baseline), model_states=model_states)
            for count in counts if count > 0]
        with ProcessPoolExecutor(max_workers=self.workers) as executor:
            for result in executor.map(_run_traversal_worker, tasks):
                self._merge_worker_result(seat, result)

    def step(self, *, traversals_per_player: int, value_steps: int,
             batch_size: int):
        if min(traversals_per_player, value_steps, batch_size) < 1:
            raise ValueError("Counts must be positive")
        iteration = self.iterations + 1
        for seat in (0, 1):
            start = perf_counter()
            if self.workers == 1:
                self._traverse_seat(seat, iteration, traversals_per_player)
            else:
                self._parallel_traverse(seat, iteration, traversals_per_player)
            self.traversal_seconds += perf_counter() - start
            memory = self.advantages[seat]
            fresh = AdvantageModel(self.config, self.seed + iteration * 100 + seat)
            stratify_key = ((lambda sample: holdem_encoding.street_of(sample.state))
                           if self.stratify_advantage_by_street else None)
            start = perf_counter()
            for _ in range(value_steps):
                states, masks, targets, weights = memory.sample(
                    min(batch_size, len(memory)), with_iterations=True,
                    stratify_key=stratify_key)
                fresh.learn(states, masks, targets, weights)
            self.value_fitting_seconds += perf_counter() - start
            self.models[seat] = fresh
            self._policy_cache.clear()
        self.traversals_per_player += traversals_per_player
        self.iterations = iteration

    def save_training_state(self, path: Path, *, settings: dict | None = None) -> None:
        """Atomically save enough state to continue at the next iteration."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 2,
            "encoding_version": holdem_encoding.ENCODING_VERSION,
            "config": asdict(self.config), "seed": self.seed,
            "settings": settings or {},
            "negative_regret_fallback": self.negative_regret_fallback,
            "probe_fraction": self.probe_fraction,
            "opponent_exploration": self.opponent_exploration,
            "baseline_learning_rate": self.baseline_learning_rate,
            "value_baseline": self._value_baseline,
            "stratify_advantage_by_street": self.stratify_advantage_by_street,
            "probe_rng_state": self._probe_rng.getstate(),
            "iterations": self.iterations,
            "traversals_per_player": self.traversals_per_player,
            "decision_visits": self.decision_visits,
            "traversal_seconds": self.traversal_seconds,
            "value_fitting_seconds": self.value_fitting_seconds,
            "rng_state": self._rng.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "models": {seat: {"network": model.network.state_dict(),
                               "optimizer": model.optimizer.state_dict(),
                               "updates": model.updates}
                       for seat, model in self.models.items()},
            "advantages": {seat: _pack_reservoir(self.advantages[seat])
                           for seat in (0, 1)},
            "advantage_probes": {seat: _pack_reservoir(self.advantage_probes[seat])
                                 for seat in (0, 1)},
            "strategy_memory": _pack_reservoir(self.strategy_memory),
        }
        temporary = path.with_name(path.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)

    @classmethod
    def load_training_state(cls, path: Path) -> tuple["HoldemDeepCFRTrainer", dict]:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved.get("format_version") not in (1, 2) or
                saved.get("encoding_version") != holdem_encoding.ENCODING_VERSION):
            raise ValueError("Unsupported Hold'em training checkpoint")
        config = AdvantageConfig(**saved["config"])
        if config.game != "holdem":
            raise ValueError("Training checkpoint is for another game")
        capacity = saved["strategy_memory"]["capacity"]
        trainer = cls(seed=saved["seed"], reservoir_capacity=capacity,
                      hidden_size=config.hidden_size,
                      learning_rate=config.learning_rate,
                      negative_regret_fallback=saved.get("negative_regret_fallback", "uniform"),
                      probe_fraction=saved.get("probe_fraction", 0.0),
                      opponent_exploration=saved.get("opponent_exploration", 0.0),
                      baseline_learning_rate=saved.get("baseline_learning_rate", 0.0),
                      stratify_advantage_by_street=saved.get(
                          "stratify_advantage_by_street", False))
        trainer._value_baseline = saved.get("value_baseline", {})
        for seat in (0, 1):
            model_state = saved["models"][seat]
            trainer.models[seat].network.load_state_dict(model_state["network"])
            trainer.models[seat].optimizer.load_state_dict(model_state["optimizer"])
            trainer.models[seat].updates = model_state["updates"]
            trainer.models[seat].network.eval()
            if saved["advantages"][seat]["capacity"] != capacity:
                raise ValueError("Saved memory capacities disagree")
            trainer.advantages[seat] = _unpack_reservoir(
                saved["advantages"][seat], "advantage")
            if "advantage_probes" in saved:
                trainer.advantage_probes[seat] = _unpack_reservoir(
                    saved["advantage_probes"][seat], "advantage")
        if "probe_rng_state" in saved:
            trainer._probe_rng.setstate(saved["probe_rng_state"])
        trainer.strategy_memory = _unpack_reservoir(
            saved["strategy_memory"], "strategy")
        trainer.iterations = saved["iterations"]
        trainer.traversals_per_player = saved["traversals_per_player"]
        trainer.decision_visits = saved["decision_visits"]
        trainer.traversal_seconds = saved["traversal_seconds"]
        trainer.value_fitting_seconds = saved["value_fitting_seconds"]
        trainer._rng.setstate(saved["rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        return trainer, saved.get("settings", {})

    def fit_snapshot_policy(self, *, steps: int, batch_size: int):
        """Fit a policy without advancing the training reservoir's RNG."""
        rng_state = self.strategy_memory._rng.getstate()
        try:
            return self.fit_average_policy(steps=steps, batch_size=batch_size)
        finally:
            self.strategy_memory._rng.setstate(rng_state)


def train(*, iterations: int = 10, traversals_per_player: int = 10,
          value_steps: int = 100, policy_steps: int = 500,
          batch_size: int = 128, reservoir_capacity: int = 100_000,
          hidden_size: int = 128, learning_rate: float = 0.001,
          negative_regret_fallback: str = "uniform",
          probe_fraction: float = 0.1,
          opponent_exploration: float = 0.0,
          baseline_learning_rate: float = 0.0,
          stratify_advantage_by_street: bool = False,
          workers: int = 1,
          save_iteration_models: bool = False,
          seed: int = 42, eval_pairs: int = 100, checkpoint_every: int = 5,
          validation_seed: int | None = None,
          opponent_checkpoints: tuple[Path, ...] = (),
          resume_from: Path | None = None,
          output: Path = Path("results/holdem_deep_cfr"),
          checkpoint_dir: Path = Path("checkpoints/holdem_deep_cfr")) -> dict:
    # workers is deliberately excluded from run_settings/resume equality
    # checks below: it changes only how traversals are distributed across
    # processes (and, for workers > 1, which independent RNG streams
    # produce them), never what gets computed, so it is safe to change
    # between a fresh run and any resume of it.
    if min(iterations, traversals_per_player, value_steps, policy_steps,
           batch_size, reservoir_capacity, hidden_size, checkpoint_every) < 1 or (
               eval_pairs < 0 or learning_rate <= 0 or
               negative_regret_fallback not in ("uniform", "argmax") or
               not 0 <= probe_fraction < 1 or not 0 <= opponent_exploration < 1 or
               not 0 <= baseline_learning_rate <= 1 or workers < 1):
        raise ValueError("Invalid training counts")
    output, checkpoint_dir = Path(output), Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    validation_seed = seed + 1000 if validation_seed is None else validation_seed
    run_settings = {
        "seed": seed, "traversals_per_player_per_iteration": traversals_per_player,
        "value_steps": value_steps, "policy_steps": policy_steps,
        "batch_size": batch_size, "reservoir_capacity": reservoir_capacity,
        "hidden_size": hidden_size, "learning_rate": learning_rate,
        "negative_regret_fallback": negative_regret_fallback,
        "probe_fraction": probe_fraction,
        "opponent_exploration": opponent_exploration,
        "baseline_learning_rate": baseline_learning_rate,
        "stratify_advantage_by_street": stratify_advantage_by_street,
        "save_iteration_models": save_iteration_models,
        "eval_pairs": eval_pairs, "checkpoint_every": checkpoint_every,
        "validation_seed": validation_seed,
        "opponent_checkpoints": [str(path) for path in opponent_checkpoints],
    }
    if resume_from is None:
        trainer = HoldemDeepCFRTrainer(
            seed=seed, reservoir_capacity=reservoir_capacity,
            hidden_size=hidden_size, learning_rate=learning_rate,
            negative_regret_fallback=negative_regret_fallback,
            probe_fraction=probe_fraction,
            opponent_exploration=opponent_exploration,
            baseline_learning_rate=baseline_learning_rate,
            stratify_advantage_by_street=stratify_advantage_by_street,
            workers=workers)
        curve = []
    else:
        trainer, saved_settings = HoldemDeepCFRTrainer.load_training_state(resume_from)
        trainer.workers = workers
        prior_settings = {**run_settings, **saved_settings}
        if (prior_settings != run_settings or
                trainer.negative_regret_fallback != negative_regret_fallback or
                trainer.probe_fraction != probe_fraction or
                trainer.opponent_exploration != opponent_exploration or
                trainer.baseline_learning_rate != baseline_learning_rate or
                trainer.stratify_advantage_by_street != stratify_advantage_by_street):
            raise ValueError("Resume settings differ from the saved run")
        curve_path = output / "learning_curve.json"
        curve = json.loads(curve_path.read_text(encoding="utf-8"))["rows"] if (
            curve_path.exists()) else []
        curve = [row for row in curve if row["iteration"] <= trainer.iterations]
        if iterations < trainer.iterations:
            raise ValueError("Target iterations precede the checkpoint")
    policy_path = checkpoint_dir / "average_policy.pt"
    iteration_model_dir = checkpoint_dir / "iteration_models"

    def save_iteration_model(seat: int, iteration: int):
        path = iteration_model_dir / f"seat{seat}_iter{iteration:04d}.pt"
        temporary = path.with_name(path.name + ".tmp")
        trainer.models[seat].save(temporary)
        os.replace(temporary, path)

    if save_iteration_models and trainer.iterations:
        for prior in range(1, trainer.iterations + 1):
            for seat in (0, 1):
                path = iteration_model_dir / f"seat{seat}_iter{prior:04d}.pt"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing prior iteration model: {path}")

    def record_checkpoint():
        trainer.save_training_state(checkpoint_dir / "trainer_latest.pt",
                                    settings=run_settings)
        start = perf_counter()
        policy = trainer.fit_snapshot_policy(steps=policy_steps,
                                             batch_size=batch_size)
        policy_seconds = perf_counter() - start
        policy.save(policy_path, hands=trainer.traversals_per_player * 2)
        historical_policy = checkpoint_dir / f"average_policy_iter{trainer.iterations:04d}.pt"
        policy.save(historical_policy, hands=trainer.traversals_per_player * 2)
        sd_manifest = None
        if save_iteration_models:
            sd_manifest = checkpoint_dir / f"sd_cfr_policy_iter{trainer.iterations:04d}.json"
            write_manifest(sd_manifest, iterations=trainer.iterations,
                           negative_regret_fallback=negative_regret_fallback)
            write_manifest(checkpoint_dir / "sd_cfr_policy.json",
                           iterations=trainer.iterations,
                           negative_regret_fallback=negative_regret_fallback)
        validation = benchmark(
            policy, pairs=eval_pairs, seed=validation_seed,
            opponent_checkpoints=opponent_checkpoints) if eval_pairs else None
        curve.append({"iteration": trainer.iterations,
                      "traversals_per_player": trainer.traversals_per_player,
                      "decision_visits": trainer.decision_visits,
                      "advantage_samples": [trainer.advantages[seat].seen
                                            for seat in (0, 1)],
                      "advantage_diagnostics": trainer.advantage_diagnostics(),
                      "strategy_samples": trainer.strategy_memory.seen,
                      "training_seconds": trainer.traversal_seconds +
                      trainer.value_fitting_seconds,
                      "policy_fitting_seconds": policy_seconds,
                      "policy_checkpoint": str(historical_policy),
                      "sd_cfr_policy_manifest": str(sd_manifest) if sd_manifest else None,
                      "validation": validation})
        _write_json(output / "learning_curve.json",
                    {"settings": run_settings, "rows": curve})

    if trainer.iterations and (not curve or curve[-1]["iteration"] < trainer.iterations):
        record_checkpoint()
    for _ in range(trainer.iterations, iterations):
        next_iteration = trainer.iterations + 1
        if save_iteration_models:
            # Seat 1 is the sampled opponent during seat 0's traversal.
            save_iteration_model(1, next_iteration)
        trainer.step(traversals_per_player=traversals_per_player,
                     value_steps=value_steps, batch_size=batch_size)
        if save_iteration_models:
            # Seat 0 is the sampled opponent after its update, during seat 1's traversal.
            save_iteration_model(0, trainer.iterations)
        print(f"iteration={trainer.iterations}/{iterations} "
              f"strategy_samples={trainer.strategy_memory.seen}", flush=True)
        if trainer.iterations % checkpoint_every == 0 or trainer.iterations == iterations:
            record_checkpoint()
    if not curve or curve[-1]["iteration"] != iterations:
        raise RuntimeError("No policy checkpoint at target iteration")
    for seat, model in trainer.models.items():
        model.save(checkpoint_dir / f"advantage_seat{seat}.pt")
    report = {
        "settings": {**run_settings, "iterations": iterations},
        "training": {"decision_visits": trainer.decision_visits,
                     "advantage_samples": [trainer.advantages[seat].seen for seat in (0, 1)],
                     "advantage_probe_samples": [trainer.advantage_probes[seat].seen
                                                 for seat in (0, 1)],
                     "advantage_diagnostics": trainer.advantage_diagnostics(),
                     "strategy_samples": trainer.strategy_memory.seen,
                     "traversal_seconds": trainer.traversal_seconds,
                     "value_fitting_seconds": trainer.value_fitting_seconds,
                     "policy_fitting_seconds": sum(row["policy_fitting_seconds"]
                                                   for row in curve)},
        "average_policy_checkpoint": str(policy_path),
        "sd_cfr_policy_manifest": (str(checkpoint_dir / "sd_cfr_policy.json")
                                   if save_iteration_models else None),
        "training_state_checkpoint": str(checkpoint_dir / "trainer_latest.pt"),
        "learning_curve": str(output / "learning_curve.json"),
        "benchmark": curve[-1]["validation"],
    }
    _write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--traversals-per-player", type=int, default=10)
    parser.add_argument("--value-steps", type=int, default=100)
    parser.add_argument("--policy-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reservoir-capacity", type=int, default=100_000)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--negative-regret-fallback", choices=("uniform", "argmax"),
                        default="uniform")
    parser.add_argument("--probe-fraction", type=float, default=0.1)
    parser.add_argument("--opponent-exploration", type=float, default=0.0,
                        help="Off-policy epsilon mixed into opponent-node sampling "
                             "during traversal, importance-weighted to stay unbiased. "
                             "0 (default) reproduces prior on-policy sampling exactly.")
    parser.add_argument("--baseline-learning-rate", type=float, default=0.0,
                        help="EMA rate for a VR-MCCFR-style (traverser, street, action) "
                             "control-variate baseline that reduces the variance of "
                             "--opponent-exploration's importance-weighted correction. "
                             "0 (default) is the plain importance-weighted estimator.")
    parser.add_argument("--stratify-advantage-by-street", action="store_true",
                        help="Draw value-fitting batches with roughly equal "
                             "representation across betting streets instead of "
                             "uniformly from the (river-dominated) raw reservoir.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Split each iteration's traversal collection across "
                             "this many worker processes. 1 (default) is the "
                             "unchanged single-process path; > 1 trades strict "
                             "single-process reproducibility for wall-clock speed.")
    parser.add_argument("--save-iteration-models", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-pairs", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--validation-seed", type=int)
    parser.add_argument("--opponent-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/holdem_deep_cfr"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/holdem_deep_cfr"))
    args = parser.parse_args()
    options = vars(args)
    options["opponent_checkpoints"] = tuple(options.pop("opponent_checkpoint"))
    print(json.dumps(train(**options), indent=2))


if __name__ == "__main__":
    main()
