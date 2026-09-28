from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from src.agents.cfr_agent import CFRAgent, information_sets
from src.agents.equilibrium_agent import EquilibriumAgent
from src.env.kuhn_poker import Action, Card, KuhnPoker
from src.evaluation.equilibrium_benchmark import (
    exact_expected_payoff, worst_case_against_policy,
)
from src.training.train_cfr import CFRTrainer, train


class CFRTests(unittest.TestCase):
    def test_regret_matching_and_full_information_sets(self):
        self.assertEqual(CFRTrainer.regret_match([-2, -3]), (0.5, 0.5))
        self.assertEqual(CFRTrainer.regret_match([1, 3]), (0.25, 0.75))
        self.assertEqual(len(information_sets()), 12)
        trainer = CFRTrainer()
        initial = trainer.average_agent()
        for key in information_sets():
            self.assertEqual(initial.first_action_probability[key], 0.5)
        trainer.step()
        self.assertEqual(trainer.iterations, 1)
        self.assertTrue(any(any(value != 0 for value in regrets)
                            for regrets in trainer.regret_sum.values()))

    def test_average_policy_converges_and_checkpoint_roundtrips(self):
        trainer = CFRTrainer()
        for _ in range(5_000):
            trainer.step()
        learned = trainer.average_agent()
        value = float(exact_expected_payoff(learned, learned))
        self.assertAlmostEqual(value, -1 / 18, delta=0.005)
        worst = worst_case_against_policy(learned)["by_seat"]
        self.assertLess(-sum(worst) / 2, 0.005)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cfr.json"
            learned.save(path, iterations=trainer.iterations)
            restored = CFRAgent.load(path, seed=3)
            self.assertEqual(restored.first_action_probability,
                             learned.first_action_probability)
            self.assertEqual(exact_expected_payoff(restored, EquilibriumAgent()),
                             exact_expected_payoff(learned, EquilibriumAgent()))
            env = KuhnPoker()
            env.reset(cards=(Card.JACK, Card.KING))
            observation = env.observe(0)
            probabilities = restored.action_probabilities(observation)
            self.assertEqual(sum(probabilities.values()), Fraction(1))
            self.assertIn(restored.act(observation), (Action.CHECK, Action.BET))

    def test_training_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train(10, 5, root / "results", root / "checkpoints", None)
            self.assertEqual([row["iterations"] for row in report["metrics"]], [0, 5, 10])
            self.assertTrue((root / "results/metrics.json").is_file())
            self.assertTrue((root / "results/exploitability.png").is_file())
            self.assertTrue((root / "results/strategy_comparison.md").is_file())
            self.assertTrue((root / "checkpoints/agent_10.json").is_file())


if __name__ == "__main__":
    unittest.main()
