from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from src.agents.dqn_agent import DQNAgent
from src.agents.equilibrium_agent import EquilibriumAgent
from src.env.kuhn_poker import Action, Card, KuhnPoker
from src.evaluation.equilibrium_benchmark import (
    benchmark, exact_expected_payoff, reference_table,
    worst_case_against_equilibrium,
)


class EquilibriumBenchmarkTests(unittest.TestCase):
    def test_published_probabilities_map_to_our_actions(self):
        agent = EquilibriumAgent(Fraction(1, 2), seed=4)
        env = KuhnPoker()
        env.reset(cards=(Card.JACK, Card.KING))
        self.assertEqual(agent.action_probabilities(env.observe(0))[Action.BET], Fraction(1, 6))
        env.step(Action.CHECK)
        self.assertEqual(agent.action_probabilities(env.observe(1))[Action.BET], Fraction(1))
        env.step(Action.BET)
        self.assertEqual(agent.action_probabilities(env.observe(0))[Action.CALL], Fraction(0))
        env.reset(cards=(Card.QUEEN, Card.JACK))
        env.step(Action.BET)
        self.assertEqual(agent.action_probabilities(env.observe(1))[Action.CALL], Fraction(0))
        env.reset(cards=(Card.JACK, Card.QUEEN))
        env.step(Action.BET)
        self.assertEqual(agent.action_probabilities(env.observe(1))[Action.CALL], Fraction(1, 3))
        self.assertEqual(len(reference_table(agent)), 12)
        with self.assertRaises(ValueError):
            EquilibriumAgent(Fraction(2))

    def test_game_value_and_pure_best_responses_match_published_result(self):
        for gamma in (Fraction(0), Fraction(1, 2), Fraction(1)):
            reference = EquilibriumAgent(gamma)
            self.assertEqual(exact_expected_payoff(reference, reference), Fraction(-1, 18))
            self.assertEqual(worst_case_against_equilibrium(reference)["fractions"],
                             ["-1/18", "1/18"])

    def test_checkpoint_comparison_is_exact_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.pt"
            DQNAgent(seed=7).save(path)
            reports = [benchmark({"agent": path}) for _ in range(2)]
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(reports[0]["reference_value_for_seat_0"]["fraction"], "-1/18")
            self.assertEqual(len(reports[0]["reference_strategy"]), 12)


if __name__ == "__main__":
    unittest.main()
