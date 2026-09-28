from pathlib import Path
import tempfile
import unittest

import torch

from src.agents.dqn_agent import DQNAgent
from src.env.kuhn_poker import Action, Card
from src.evaluation.kuhn_exact import best_response, policy_table
from src.evaluation.strategy_report import (
    build_report, reached_response_states, render_markdown, response_table,
)


class AlwaysBet:
    def act(self, observation):
        return Action.BET if Action.BET in observation.legal_actions else Action.CALL


class StrategyReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_best_response_reachability_keeps_card_private(self):
        agent = AlwaysBet()
        best = best_response(agent)
        fixed = {seat: policy_table(agent, seat) for seat in (0, 1)}
        responses = {seat: response_table(best, seat) for seat in (0, 1)}
        reached = reached_response_states(fixed, responses)
        self.assertEqual(len(responses[0]), 6)
        self.assertEqual(len(responses[1]), 6)
        for card in Card:
            self.assertIn((0, card, ()), reached)
            self.assertIn((1, card, (Action.BET,)), reached)
            self.assertNotIn((1, card, (Action.CHECK,)), reached)

    def test_report_covers_every_decision_and_legal_q_value(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = DQNAgent(seed=1)
            selected = DQNAgent(seed=2)
            final = DQNAgent(seed=3)
            for agent, bias in ((initial, [2., 0., 1., 0.]),
                                (selected, [0., 3., -1., 2.]),
                                (final, [2., 0., 1., 0.])):
                with torch.no_grad():
                    for parameter in agent.online.parameters():
                        parameter.zero_()
                    agent.online.layers[-1].bias.copy_(torch.tensor(bias))
            paths = {name: root / f"{name}.pt" for name in ("initial", "selected", "final")}
            for name, agent in (("initial", initial), ("selected", selected), ("final", final)):
                agent.save(paths[name])
            report = build_report(paths)
            self.assertEqual(list(report["checkpoints"]), ["initial", "selected", "final"])
            self.assertEqual(len(report["policy_changes"]), 2)
            self.assertTrue(report["policy_changes"]["initial_to_selected"])
            self.assertEqual(len(report["one_change_effects"]["initial_to_selected"]),
                             len(report["policy_changes"]["initial_to_selected"]))
            for record in report["checkpoints"].values():
                self.assertEqual(len(record["decisions"]), 12)
                self.assertEqual(len(record["sha256"]), 64)
                keys = {(r["seat"], r["card"], r["history"]) for r in record["decisions"]}
                self.assertEqual(len(keys), 12)
                for row in record["decisions"]:
                    self.assertEqual(set(row["legal_actions"]), set(row["q_values"]))
                    self.assertIn(row["greedy_action"], row["legal_actions"])
                    self.assertIn(row["best_response_action_in_this_seat"], row["legal_actions"])
                    self.assertIsInstance(row["best_response_reaches_state"], bool)
            self.assertEqual(report["checkpoints"]["initial"]["exact_vs_first"]["mean_reward"], 0)
            markdown = render_markdown(report)
            self.assertEqual(markdown.count("| Card | Public history |"), 6)
            self.assertIn("off-path", markdown)
            self.assertIn("initial → selected", markdown)
            self.assertIn("One-change experiments", markdown)


if __name__ == "__main__":
    unittest.main()
