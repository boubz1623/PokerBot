from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.agents.advantage_network import AdvantageConfig, AdvantageModel
from src.agents.neural_policy import NeuralPolicy
from src.evaluation.mccfr_learning_curve import learning_curve
from src.rl.traversal_buffer import TraversalReservoir
from src.training.train_advantage_probe import train_probe
from src.training.train_mccfr import ExternalSamplingMCCFR, TraversalSample


class AdvantageProbeTests(unittest.TestCase):
    def test_collection_does_not_change_seeded_mccfr(self):
        baseline = ExternalSamplingMCCFR("kuhn", seed=9)
        sampled = ExternalSamplingMCCFR("kuhn", seed=9)
        records = []
        for _ in range(20):
            baseline.step()
            sampled.step(on_sample=records.append)
        self.assertEqual(baseline.regrets, sampled.regrets)
        self.assertEqual(baseline.strategy_sum, sampled.strategy_sum)
        self.assertTrue(any(row.kind == "advantage" for row in records))
        self.assertTrue(any(row.kind == "strategy" for row in records))
        for row in records:
            self.assertEqual(row.state.shape, (9,))
            self.assertEqual(row.legal_mask.shape, (4,))
            self.assertEqual(row.targets.shape, (4,))
            self.assertTrue(np.all(row.targets[~row.legal_mask] == 0))
            self.assertEqual(row.seat, row.key[0])
            if row.kind == "strategy":
                self.assertAlmostEqual(row.targets.sum(), 1)
        leduc_baseline = ExternalSamplingMCCFR("leduc", seed=3)
        leduc_sampled = ExternalSamplingMCCFR("leduc", seed=3)
        leduc_records = []
        for _ in range(5):
            leduc_baseline.step()
            leduc_sampled.step(on_sample=leduc_records.append)
        self.assertEqual(leduc_baseline.regrets, leduc_sampled.regrets)
        self.assertEqual(leduc_baseline.strategy_sum, leduc_sampled.strategy_sum)
        self.assertTrue(leduc_records)
        self.assertTrue(all(row.state.shape == (57,) and row.targets.shape == (5,)
                            for row in leduc_records))

    def test_reservoir_keeps_owned_bounded_samples(self):
        trainer = ExternalSamplingMCCFR("kuhn", seed=1)
        records = []
        trainer.step(on_sample=records.append)
        memory = TraversalReservoir(2, seed=3)
        for record in records:
            memory.push(record)
        self.assertEqual(memory.seen, len(records))
        self.assertEqual(len(memory), 2)
        state, mask, targets = memory.sample(2)
        self.assertEqual(state.shape, (2, 9))
        self.assertEqual(mask.shape, (2, 4))
        self.assertEqual(targets.shape, (2, 4))
        original = memory.items[0].state.copy()
        state[0].fill(-1)
        self.assertTrue(np.array_equal(memory.items[0].state, original))

    def _push_group(self, memory, group, count):
        mask = np.array([True, True, False, False])
        targets = np.zeros(4, dtype=np.float32)
        for index in range(count):
            state = np.zeros(9, dtype=np.float32)
            state[0] = group
            memory.push(TraversalSample("advantage", "kuhn", 1, 0,
                                        (group, index), state, mask, targets))

    def test_stratified_sampling_balances_uneven_groups(self):
        # A group key derived from stored state content (here just state[0])
        # lets the test recover, from sample()'s returned states array alone,
        # which group each drawn row came from.
        memory = TraversalReservoir(1000, seed=5)
        self._push_group(memory, group=0, count=200)
        self._push_group(memory, group=1, count=20)
        states, _, _, _ = memory.sample(
            40, with_iterations=True, stratify_key=lambda sample: int(sample.state[0]))
        groups, counts = np.unique(states[:, 0], return_counts=True)
        self.assertEqual(dict(zip(groups.astype(int).tolist(), counts.tolist())),
                         {0: 20, 1: 20})

    def test_stratified_sampling_takes_every_item_from_undersized_group(self):
        memory = TraversalReservoir(1000, seed=6)
        self._push_group(memory, group=0, count=100)
        self._push_group(memory, group=1, count=5)
        self._push_group(memory, group=2, count=100)
        states, _, _, _ = memory.sample(
            30, with_iterations=True, stratify_key=lambda sample: int(sample.state[0]))
        groups, counts = np.unique(states[:, 0], return_counts=True)
        result = dict(zip(groups.astype(int).tolist(), counts.tolist()))
        self.assertEqual(result[1], 5)  # every item from the undersized group
        self.assertEqual(result[0] + result[2], 25)  # shortfall redistributed
        self.assertLessEqual(abs(result[0] - result[2]), 1)

    def test_stratified_sampling_without_key_matches_uniform_sampling(self):
        # No stratify_key must take the exact original code path.
        memory = TraversalReservoir(1000, seed=7)
        self._push_group(memory, group=0, count=50)
        rng_state = memory._rng.getstate()
        expected = memory._rng.sample(memory.items, 10)
        memory._rng.setstate(rng_state)
        states, _, _, _ = memory.sample(10, with_iterations=True)
        np.testing.assert_array_equal(states, np.stack([item.state for item in expected]))

    def test_advantage_model_fits_masked_targets_and_roundtrips(self):
        model = AdvantageModel(AdvantageConfig(game="kuhn", hidden_size=16), seed=2)
        states = np.zeros((8, 9), dtype=np.float32)
        states[:, 0] = 1
        masks = np.zeros((8, 4), dtype=bool)
        masks[:, :2] = True
        targets = np.zeros((8, 4), dtype=np.float32)
        targets[:, 0] = 1
        targets[:, 1] = -1
        before = np.mean((model.predict_batch(states)[:, :2] - targets[:, :2]) ** 2)
        for _ in range(300):
            model.learn(states, masks, targets)
        after = np.mean((model.predict_batch(states)[:, :2] - targets[:, :2]) ** 2)
        self.assertLess(after, before / 10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "advantage.pt"
            model.save(path)
            loaded = AdvantageModel.load(path)
            np.testing.assert_allclose(model.predict_batch(states), loaded.predict_batch(states))

    def test_probe_and_curve_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train_probe(game="kuhn", iterations=100, steps=30,
                                 batch_size=16, seed=6,
                                 output=root / "probe", checkpoint_dir=root / "models")
            self.assertEqual(report["settings"]["iterations"], 100)
            self.assertGreater(report["decision_visits"], 200)
            self.assertGreaterEqual(report["tabular_average"]["exploitability"], 0)
            self.assertGreaterEqual(report["neural_average"]["exploitability"], 0)
            self.assertEqual(report["neural_average"]["evaluated_information_sets"], 12)
            self.assertTrue((root / "probe/metrics.json").is_file())
            self.assertTrue((root / "models/advantage_seat0.pt").is_file())
            self.assertEqual(NeuralPolicy.load(root / "models/average_policy.pt").config.game,
                             "kuhn")
            curve = learning_curve(seeds=(1, 2), milestones=(0, 2),
                                   output=root / "curve", checkpoint_dir=root / "curve_models")
            self.assertEqual(len(curve["runs"]), 4)
            self.assertTrue((root / "curve/exploitability.png").is_file())
            self.assertTrue((root / "curve/report.md").is_file())


if __name__ == "__main__":
    unittest.main()
