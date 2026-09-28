from pathlib import Path
import tempfile
import unittest

from src.agents.cfr_agent import CFRAgent
from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.env.kuhn_poker import Card as KuhnCard, KuhnPoker
from src.env.leduc_poker import Card as LeducCard, LeducPoker
from src.evaluation.mccfr_benchmark import benchmark
from src.training.train_cfr import CFRTrainer
from src.training.train_mccfr import ExternalSamplingMCCFR, exploitability, train


class MCCFRTests(unittest.TestCase):
    def test_sampled_initial_regrets_match_full_tree_in_expectation(self):
        baseline = CFRTrainer()
        baseline.step()
        totals = {key: [0.0, 0.0] for key in baseline.regret_sum}
        samples = 2_000
        for seed in range(samples):
            trainer = ExternalSamplingMCCFR("kuhn", seed=seed)
            trainer.step()
            for key, values in trainer.regrets.items():
                for index, value in enumerate(values):
                    totals[key][index] += value / samples
        for key, values in baseline.regret_sum.items():
            for index, value in enumerate(values):
                self.assertAlmostEqual(totals[key][index], value, delta=0.03)

    def test_seeded_traversals_and_complete_kuhn_policy(self):
        first = ExternalSamplingMCCFR("kuhn", seed=13)
        second = ExternalSamplingMCCFR("kuhn", seed=13)
        self.assertEqual(len(first.actions), 12)
        for _ in range(100):
            first.step()
            second.step()
        self.assertEqual(first.regrets, second.regrets)
        self.assertEqual(first.strategy_sum, second.strategy_sum)
        self.assertGreater(first.decision_visits, 2 * first.iterations)
        self.assertTrue(any(any(value != 0 for value in regrets)
                            for regrets in first.regrets.values()))
        self.assertLess(exploitability("kuhn", first.average_agent()),
                        exploitability("kuhn", ExternalSamplingMCCFR("kuhn").average_agent()))

    def test_kuhn_checkpoint_uses_existing_policy_format(self):
        trainer = ExternalSamplingMCCFR("kuhn", seed=21)
        for _ in range(300):
            trainer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kuhn.json"
            trainer.average_agent().save(path, iterations=trainer.iterations)
            loaded = CFRAgent.load(path)
            self.assertEqual(loaded.first_action_probability,
                             trainer.average_agent().first_action_probability)
            env = KuhnPoker()
            env.reset(cards=(KuhnCard.JACK, KuhnCard.KING))
            self.assertEqual(sum(loaded.action_probabilities(env.observe(0)).values()), 1)

    def test_leduc_policy_covers_unvisited_information_sets_and_roundtrips(self):
        trainer = ExternalSamplingMCCFR("leduc", seed=7)
        self.assertEqual(len(trainer.actions), 936)
        initial = trainer.average_agent()
        self.assertAlmostEqual(exploitability("leduc", initial), 2.373611111111111,
                               places=5)
        for _ in range(1_000):
            trainer.step()
        self.assertGreater(trainer.decision_visits, 2 * trainer.iterations)
        agent = trainer.average_agent()
        self.assertLess(exploitability("leduc", agent),
                        exploitability("leduc", initial))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leduc.json"
            agent.save(path, iterations=trainer.iterations)
            loaded = LeducCFRAgent.load(path)
            env = LeducPoker()
            env.reset(cards=(LeducCard.JACK_0, LeducCard.QUEEN_0, LeducCard.KING_0))
            self.assertEqual(loaded.action_probabilities(env.observe(0)),
                             agent.action_probabilities(env.observe(0)))
            self.assertEqual(len(loaded.policy), 936)

    def test_training_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = train(game="kuhn", iterations=5, eval_every=3, seed=2,
                           output=root / "results", checkpoint_dir=root / "checkpoints")
            self.assertEqual([row["iterations"] for row in result["metrics"]], [0, 3, 5])
            self.assertTrue((root / "results/metrics.json").is_file())
            self.assertTrue((root / "checkpoints/agent_5.json").is_file())

    def test_equal_time_benchmark_writes_comparable_policies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = benchmark(kuhn_seconds=0.001, leduc_seconds=0.001,
                               seeds=(3,), output=root / "results",
                               checkpoint_dir=root / "checkpoints")
            self.assertEqual(len(result["runs"]), 4)
            self.assertTrue((root / "results/summary.json").is_file())
            self.assertTrue((root / "results/report.md").is_file())
            for row in result["runs"]:
                self.assertGreater(row["iterations"], 0)
                self.assertGreaterEqual(row["training_seconds"], row["budget_seconds"])
                self.assertGreaterEqual(row["exploitability"], 0)
                self.assertTrue(Path(row["checkpoint"]).is_file())


if __name__ == "__main__":
    unittest.main()
