from collections import namedtuple
from pathlib import Path
import random
from statistics import mean, pstdev
import tempfile
import unittest

import numpy as np
import torch

from src.agents.advantage_network import AdvantageConfig, AdvantageModel
from src.agents.neural_policy import NeuralPolicy
from src.env.kuhn_poker import Action, Card, KuhnPoker
from src.evaluation.deep_cfr_benchmark import benchmark
from src.training.train_advantage_probe import CachedNeuralPolicy
from src.training.train_deep_cfr import DeepCFRTrainer, train_deep_cfr
from src.training.train_mccfr import (ExternalSamplingMCCFR,
                                      exploitability, make_traversal_sample)


class DeepCFRTests(unittest.TestCase):
    def test_seeded_online_updates_are_reproducible(self):
        first = DeepCFRTrainer(game="kuhn", seed=17, reservoir_capacity=50)
        second = DeepCFRTrainer(game="kuhn", seed=17, reservoir_capacity=50)
        for _ in range(3):
            first.step(traversals_per_player=4, value_steps=3, batch_size=8)
            second.step(traversals_per_player=4, value_steps=3, batch_size=8)
        self.assertEqual(first.decision_visits, second.decision_visits)
        self.assertEqual(first.strategy_memory.seen, second.strategy_memory.seen)
        for left, right in zip(first.strategy_memory.items, second.strategy_memory.items):
            self.assertEqual(left.key, right.key)
            np.testing.assert_array_equal(left.targets, right.targets)
        env = KuhnPoker()
        env.reset(cards=(Card.JACK, Card.KING))
        self.assertEqual(first.strategy(env.observe(0)), second.strategy(env.observe(0)))

    def test_baseline_defaults_to_zero_and_off(self):
        trainer = DeepCFRTrainer(game="kuhn", seed=1)
        self.assertEqual(trainer.baseline_learning_rate, 0.0)
        self.assertEqual(trainer._value_baseline, {})

    def test_baseline_control_variate_is_unbiased_and_reduces_variance(self):
        # Exercise the exact control-variate construction used in _visit's
        # opponent branch (VR-MCCFR / Schmid et al. 2019), independent of
        # the game tree: a known true action distribution p, an off-policy
        # sampling distribution q, and known per-action "true" values with
        # deliberately high spread. The estimator's Monte Carlo average must
        # converge to sum(p*v) regardless of the baseline (unbiasedness);
        # a baseline pre-seeded near the true values must sharply cut the
        # estimator's variance versus the plain b=0 estimator.
        Fake = namedtuple("Fake", ["round"])
        observation = Fake(round=0)
        actions = (Action.CHECK, Action.BET)
        probabilities = (0.7, 0.3)
        epsilon = 0.5
        sampling_probabilities = tuple((1 - epsilon) * p + epsilon / 2
                                       for p in probabilities)
        true_values = (10.0, -40.0)
        true_expectation = sum(p * v for p, v in zip(probabilities, true_values))

        def run(trainer, trials=6000):
            rng = random.Random(0)
            estimates = []
            for _ in range(trials):
                chosen = 0 if rng.random() < sampling_probabilities[0] else 1
                value = true_values[chosen]
                baseline = trainer._baseline(0, observation, actions)
                correction = (probabilities[chosen] * (value - baseline[chosen]) /
                             sampling_probabilities[chosen])
                estimates.append(sum(p * b for p, b in zip(probabilities, baseline)) +
                                 correction)
                trainer._update_baseline(0, observation, actions[chosen], value)
            return estimates

        cold = DeepCFRTrainer(game="kuhn", seed=1)
        cold.baseline_learning_rate = 0.05
        cold_estimates = run(cold)

        warm = DeepCFRTrainer(game="kuhn", seed=1)
        warm.baseline_learning_rate = 0.05
        for action, value in zip(actions, true_values):
            warm._value_baseline[warm._baseline_key(0, observation, action)] = value
        warm_estimates = run(warm)

        self.assertAlmostEqual(mean(cold_estimates), true_expectation, delta=1.5)
        self.assertAlmostEqual(mean(warm_estimates), true_expectation, delta=1.5)
        self.assertLess(pstdev(warm_estimates), pstdev(cold_estimates) * 0.3)

    def test_advantage_network_controls_traversal_strategy(self):
        trainer = DeepCFRTrainer(game="kuhn", seed=4, reservoir_capacity=20)
        env = KuhnPoker()
        env.reset(cards=(Card.JACK, Card.KING))
        observation = env.observe(0)
        self.assertEqual(trainer.strategy(observation), (0.5, 0.5))
        trainer._policy_cache.clear()
        with torch.no_grad():
            trainer.models[0].network.layers[-1].bias[int(Action.BET)] = 2
        self.assertEqual(trainer.strategy(observation), (0.0, 1.0))
        trainer.step(traversals_per_player=3, value_steps=2, batch_size=4)
        self.assertEqual(trainer.traversals_per_player, 3)
        self.assertGreater(trainer.advantages[0].seen, 0)
        self.assertGreater(trainer.advantages[1].seen, 0)
        self.assertGreater(trainer.strategy_memory.seen, 0)
        for memory in (*trainer.advantages.values(), trainer.strategy_memory):
            self.assertTrue(all(item.iteration == 1 for item in memory.items))
            self.assertTrue(all(np.all(item.targets[~item.legal_mask] == 0)
                                for item in memory.items))

    def test_sampled_average_uses_iteration_weights(self):
        trainer = DeepCFRTrainer(game="kuhn", seed=1)
        env = KuhnPoker()
        env.reset(cards=(Card.JACK, Card.KING))
        observation = env.observe(0)
        key = trainer._key(observation)
        for iteration, probabilities in ((1, (1.0, 0.0)), (3, (0.0, 1.0))):
            trainer.strategy_memory.push(make_traversal_sample(
                "strategy", "kuhn", iteration, observation, key,
                observation.legal_actions, probabilities))
        actions = ExternalSamplingMCCFR("kuhn").actions
        agent = trainer.sampled_average_agent(actions)
        self.assertAlmostEqual(agent.first_action_probability[key], 0.25)

    def test_weighted_training_and_little_game_runs(self):
        model = AdvantageModel(AdvantageConfig(game="kuhn", hidden_size=8), seed=1)
        states = np.zeros((2, 9), dtype=np.float32)
        masks = np.array([[True, True, False, False]] * 2)
        targets = np.zeros((2, 4), dtype=np.float32)
        targets[1, :2] = (1, -1)
        loss = model.learn(states, masks, targets, np.array([1, 10], dtype=np.float32))
        self.assertTrue(np.isfinite(loss))
        with self.assertRaises(ValueError):
            model.learn(states, masks, targets, np.array([0, 1], dtype=np.float32))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train_deep_cfr(game="kuhn", iterations=2,
                                    traversals_per_player=3, value_steps=2,
                                    policy_steps=10, batch_size=8, seed=5,
                                    output=root / "kuhn", checkpoint_dir=root / "kuhn_models")
            self.assertEqual(report["deep_cfr"]["traversals_per_player"], 6)
            self.assertEqual(report["tabular_mccfr"]["traversals_per_player"], 6)
            self.assertGreaterEqual(report["sampled_average"]["exploitability"], 0)
            self.assertLessEqual(report["deep_cfr"]["strategy_sample_information_sets"],
                                 report["deep_cfr"]["total_information_sets"])
            self.assertTrue((root / "kuhn/metrics.json").is_file())
            policy = NeuralPolicy.load(root / "kuhn_models/average_policy.pt")
            self.assertAlmostEqual(exploitability("kuhn", CachedNeuralPolicy(policy, "kuhn")),
                                   report["deep_cfr"]["exploitability"])
            self.assertEqual(AdvantageModel.load(root / "kuhn_models/advantage_seat0.pt")
                             .config.game, "kuhn")
            leduc = train_deep_cfr(game="leduc", iterations=1,
                                   traversals_per_player=2, value_steps=1,
                                   policy_steps=2, batch_size=4, seed=6,
                                   output=root / "leduc", checkpoint_dir=root / "leduc_models")
            self.assertEqual(leduc["deep_cfr"]["traversals_per_player"], 2)
            self.assertGreaterEqual(leduc["deep_cfr"]["exploitability"], 0)

    def test_multi_seed_benchmark_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = benchmark(games=("kuhn",), seeds=(1, 2), iterations=1,
                               traversals_per_player=2, value_steps=1,
                               policy_steps=2, batch_size=4,
                               output=root / "results",
                               checkpoint_dir=root / "checkpoints")
            self.assertEqual(len(result["runs"]), 2)
            self.assertTrue((root / "results/report.md").is_file())
            self.assertTrue((root / "results/comparison.png").is_file())
            self.assertTrue(all(row["traversals_per_player"] == 2
                                for row in result["runs"]))
            self.assertTrue(all("sampled_average_exploitability" in row
                                for row in result["runs"]))


if __name__ == "__main__":
    unittest.main()
