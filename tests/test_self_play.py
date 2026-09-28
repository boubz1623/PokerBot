from pathlib import Path
import tempfile
import unittest

import torch

from src.agents.dqn_agent import DQNAgent
from src.env.kuhn_poker import Action
from src.evaluation.kuhn_exact import best_response, exact_match, policy_table
from src.training.train_self_play import select_checkpoint, train_self_play


class AlwaysBet:
    def act(self, observation):
        return Action.BET if Action.BET in observation.legal_actions else Action.CALL


class AlwaysCheckOrFold:
    def act(self, observation):
        return Action.CHECK if Action.CHECK in observation.legal_actions else Action.FOLD


class SelfPlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_match_is_seat_balanced_and_antisymmetric(self):
        bettor, passive = AlwaysBet(), AlwaysCheckOrFold()
        self.assertEqual(exact_match(bettor, bettor)["mean_reward"], 0)
        ab = exact_match(bettor, passive)
        ba = exact_match(passive, bettor)
        self.assertAlmostEqual(ab["mean_reward"], -ba["mean_reward"])
        self.assertEqual(len(policy_table(bettor, 0)), 6)
        self.assertEqual(len(policy_table(bettor, 1)), 6)

    def test_best_response_uses_private_information_sets(self):
        # Against an always-betting seat 0: J folds; Q and K call.
        # Averaged over six deals, seat 0 loses 1/3 chip per hand.
        result = best_response(AlwaysBet())
        self.assertAlmostEqual(result["worst_case_by_seat"][0], -1 / 3)
        response = result["best_response_actions_by_opponent_seat"][0]
        self.assertEqual(response["jack:bet"], "fold")
        self.assertEqual(response["queen:bet"], "call")
        self.assertEqual(response["king:bet"], "call")

    def test_pool_schedule_tournament_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.pt"
            DQNAgent(seed=7).save(initial)
            before = DQNAgent.load(initial)
            reports = []
            for name in ("run_a", "run_b"):
                report = train_self_play(
                    initial_checkpoint=initial, episodes=12, seed=11,
                    snapshot_every=6, random_fraction=1.0,
                    batch_size=2, warmup=2, capacity=20,
                    output=root / name,
                    checkpoint_dir=root / name / "checkpoints")
                reports.append(report)
                self.assertEqual([r["episode"] for r in report["metrics"]], [0, 6, 12])
                self.assertEqual(report["metrics"][1]["opponent_hands"],
                                 {"random": 0, "historical": 6})
                self.assertEqual(report["metrics"][2]["opponent_hands"],
                                 {"random": 6, "historical": 0})
                self.assertEqual(report["metrics"][2]["pool_size_before_snapshot"], 2)
                self.assertTrue((root / name / "metrics.json").is_file())
                self.assertTrue((root / name / "tournament.json").is_file())
                self.assertTrue((root / name / "self_play_curves.png").is_file())
                self.assertTrue((root / name / "checkpoints/agent_12.pt").is_file())
                matrix = report["tournament"]["payoff_matrix"]
                for i in range(len(matrix)):
                    self.assertAlmostEqual(matrix[i][i], 0)
                    for j in range(len(matrix)):
                        self.assertAlmostEqual(matrix[i][j], -matrix[j][i])
            self.assertEqual(reports[0]["metrics"], reports[1]["metrics"])
            self.assertEqual(reports[0]["tournament"], reports[1]["tournament"])
            self.assertEqual(reports[0]["selected_checkpoint"]["episode"],
                             reports[1]["selected_checkpoint"]["episode"])
            after = DQNAgent.load(initial)
            for old, new in zip(before.online.parameters(), after.online.parameters()):
                torch.testing.assert_close(old, new)

    def test_checkpoint_selection_prioritizes_worst_case(self):
        def row(episode, worst, random_value, initial):
            return {"episode": episode,
                    "best_response": {"mean_worst_case": worst},
                    "exact_vs_random": {"mean_reward": random_value},
                    "exact_vs_initial": {"mean_reward": initial}}
        rows = [row(0, -0.4, 0.6, 0), row(5, -0.2, 0.2, 0.1),
                row(10, -0.2, 0.3, 0.1), row(15, -0.3, 0.8, 0.2)]
        self.assertEqual(select_checkpoint(rows, Path("checkpoints"))["episode"], 10)


if __name__ == "__main__":
    unittest.main()
