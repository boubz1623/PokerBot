"""Parallelized Hold'em traversal collection: exact workers=1 backward
compatibility, correctness of multi-worker runs, and reservoir/baseline
merging."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.training.train_holdem_deep_cfr import HoldemDeepCFRTrainer, train


class HoldemParallelTrainingTests(unittest.TestCase):
    def test_workers_rejects_non_positive_values(self):
        for invalid in (0, -1):
            with self.assertRaises(ValueError):
                HoldemDeepCFRTrainer(seed=1, workers=invalid)

    def test_workers_one_matches_default_exactly(self):
        default = HoldemDeepCFRTrainer(seed=9, reservoir_capacity=500, hidden_size=8)
        explicit = HoldemDeepCFRTrainer(seed=9, reservoir_capacity=500, hidden_size=8, workers=1)
        settings = {"traversals_per_player": 20, "value_steps": 2, "batch_size": 8}
        default.step(**settings)
        explicit.step(**settings)
        self.assertEqual(default.decision_visits, explicit.decision_visits)
        self.assertEqual(default._rng.getstate(), explicit._rng.getstate())
        for seat in (0, 1):
            left, right = default.advantages[seat].items, explicit.advantages[seat].items
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                np.testing.assert_array_equal(a.targets, b.targets)

    def test_multiple_workers_populate_reservoirs_and_are_reproducible(self):
        # The real risk here is ProcessPoolExecutor hanging, failing to
        # pickle a _WorkerTask, or silently dropping results on Windows'
        # spawn start method -- running to completion with non-trivial
        # collected samples, and matching on a repeat run, is the
        # meaningful check (not bitwise equality with workers=1: see the
        # trainer's workers docstring/comment on independent RNG streams).
        settings = {"traversals_per_player": 40, "value_steps": 1, "batch_size": 8}

        def run():
            trainer = HoldemDeepCFRTrainer(seed=17, reservoir_capacity=100_000,
                                           hidden_size=8, workers=4)
            trainer.step(**settings)
            return trainer

        first, second = run(), run()
        self.assertEqual(first.decision_visits, second.decision_visits)
        self.assertGreater(first.decision_visits, 0)
        for seat in (0, 1):
            self.assertGreater(len(first.advantages[seat]), 0)
            self.assertEqual(len(first.advantages[seat]), len(second.advantages[seat]))
            for a, b in zip(first.advantages[seat].items, second.advantages[seat].items):
                np.testing.assert_array_equal(a.targets, b.targets)
        self.assertGreater(len(first.strategy_memory), 0)

    def test_multiple_workers_carry_probe_samples_and_finite_targets(self):
        trainer = HoldemDeepCFRTrainer(seed=21, reservoir_capacity=100_000, hidden_size=8,
                                       probe_fraction=0.2, workers=3)
        trainer.step(traversals_per_player=60, value_steps=1, batch_size=8)
        total_probes = sum(len(trainer.advantage_probes[seat]) for seat in (0, 1))
        self.assertGreater(total_probes, 0)
        for seat in (0, 1):
            for item in trainer.advantages[seat].items:
                self.assertTrue(np.isfinite(item.targets).all())
            for item in trainer.advantage_probes[seat].items:
                self.assertTrue(np.isfinite(item.targets).all())

    def test_multiple_workers_merge_value_baseline(self):
        trainer = HoldemDeepCFRTrainer(seed=23, reservoir_capacity=100_000, hidden_size=8,
                                       opponent_exploration=0.3, baseline_learning_rate=0.1,
                                       workers=3)
        trainer.step(traversals_per_player=60, value_steps=1, batch_size=8)
        self.assertTrue(trainer._value_baseline)
        for (traverser, street, action), value in trainer._value_baseline.items():
            self.assertIn(traverser, (0, 1))
            self.assertIn(street, (0, 1, 2, 3))
            self.assertIn(action, (0, 1, 2, 3, 4))
            self.assertTrue(np.isfinite(value))

    def test_resume_allows_changing_worker_count(self):
        # workers is deliberately excluded from the resume equality check:
        # it only changes wall-clock distribution, not what gets computed.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results"
            checkpoints = Path(directory) / "checkpoints"
            settings = dict(iterations=1, traversals_per_player=10, value_steps=2,
                            policy_steps=2, hidden_size=8, eval_pairs=0,
                            checkpoint_every=1, output=output, checkpoint_dir=checkpoints)
            train(seed=5, workers=1, **settings)
            latest = checkpoints / "trainer_latest.pt"
            # Continuing with workers=2 must not raise "Resume settings differ".
            train(seed=5, workers=2, resume_from=latest,
                  **{**settings, "iterations": 2})
            trainer, _ = HoldemDeepCFRTrainer.load_training_state(latest)
            self.assertEqual(trainer.iterations, 2)


if __name__ == "__main__":
    unittest.main()
