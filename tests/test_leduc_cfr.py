from pathlib import Path
import tempfile
import unittest

from src.agents.leduc_cfr_agent import LeducCFRAgent
from src.env.leduc_poker import Card, LeducPoker
from src.evaluation.leduc_exact import best_response
from src.training.train_leduc_cfr import LeducCFRTrainer


class LeducCFRTests(unittest.TestCase):
    def test_full_tree_information_sets_and_improvement(self):
        trainer = LeducCFRTrainer()
        self.assertEqual(len(trainer.actions), 936)
        start = best_response(trainer.average_agent())["exploitability"]
        for _ in range(10):
            trainer.step()
        agent = trainer.average_agent()
        self.assertLess(best_response(agent)["exploitability"], start)
        env = LeducPoker()
        env.reset(cards=(Card.JACK_0, Card.QUEEN_0, Card.KING_0))
        observation = env.observe(0)
        probabilities = agent.action_probabilities(observation)
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cfr.json"
            agent.save(path, iterations=10)
            restored = LeducCFRAgent.load(path)
            self.assertEqual(probabilities, restored.action_probabilities(observation))


if __name__ == "__main__":
    unittest.main()
