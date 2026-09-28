from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.agents.cfr_agent import CFRAgent, information_sets
from src.agents.neural_policy import NeuralPolicy, PolicyConfig
from src.env.kuhn_poker import Action, Card, KuhnPoker
from src.env.leduc_poker import Action as LA, Card as LC, LeducPoker
from src.evaluation.equilibrium_benchmark import worst_case_against_policy
from src.rl.encoding import encode, legal_mask
from src.rl.reservoir_buffer import ReservoirBuffer
from src.training.distill_cfr import reference_batch
from src.training.train_nfsp import train_nfsp


class NeuralPolicyTests(unittest.TestCase):
    def test_legal_probabilities_and_checkpoint_for_both_games(self):
        for game, env in (("kuhn", KuhnPoker()), ("leduc", LeducPoker())):
            policy = NeuralPolicy(PolicyConfig(game=game), seed=3)
            observation = env.reset()
            probabilities = policy.action_probabilities(observation)
            self.assertEqual(set(probabilities), set(observation.legal_actions))
            self.assertEqual(sum(probabilities.values()), 1)
            self.assertIn(policy.act(observation), observation.legal_actions)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "policy.pt"
                policy.save(path)
                restored = NeuralPolicy.load(path)
                self.assertEqual(probabilities, restored.action_probabilities(observation))

    def test_cfr_distillation_loss_and_exploitability(self):
        teacher = CFRAgent({key: .5 for key in information_sets()})
        states, masks, targets = reference_batch(teacher)
        self.assertEqual(states.shape[0], 12)
        policy = NeuralPolicy(seed=1)
        for _ in range(100):
            policy.learn(states, masks, targets.argmax(axis=1), targets)
        self.assertLess(worst_case_against_policy(policy)["by_seat"][0], 0)
        env = KuhnPoker()
        env.reset(cards=(Card.JACK, Card.KING))
        self.assertAlmostEqual(float(policy.action_probabilities(env.observe(0))[Action.CHECK]), .5,
                               delta=.05)

    def test_reservoir_and_short_nfsp_run(self):
        buffer = ReservoirBuffer(3, seed=2)
        for index in range(10):
            buffer.push(np.full(2, index, dtype=np.float32),
                        np.array([True, False]), 0)
        self.assertEqual(len(buffer), 3)
        self.assertEqual(buffer.seen, 10)
        self.assertEqual(buffer.sample(2)[0].shape, (2, 2))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfr = root / "cfr.json"
            teacher = CFRAgent({key: .5 for key in information_sets()})
            teacher.save(cfr, iterations=0)
            report = train_nfsp(cfr_checkpoint=cfr, hands=12, seed=8,
                                eval_every=6, batch_size=2, warmup=2,
                                replay_capacity=20, reservoir_capacity=20,
                                output=root / "results", checkpoint_dir=root / "checkpoints")
            self.assertEqual(report["metrics"][-1]["hand"], 12)
            self.assertTrue((root / "checkpoints/policy_12.pt").is_file())

    def test_short_leduc_nfsp_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train_nfsp(game="leduc", cfr_checkpoint=None,
                                hands=8, seed=4, eval_every=8,
                                batch_size=2, warmup=2,
                                replay_capacity=20, reservoir_capacity=20,
                                output=root / "results", checkpoint_dir=root / "checkpoints")
            self.assertEqual(report["settings"]["game"], "leduc")
            self.assertTrue((root / "checkpoints/policy_8.pt").is_file())


class LeducExactTests(unittest.TestCase):
    def test_best_response_respects_information_sets(self):
        from src.evaluation.leduc_exact import UniformPolicy, best_response, exact_match
        uniform = UniformPolicy()
        ordinary = exact_match(uniform, uniform)["by_seat"]
        worst = best_response(uniform)["worst_case_by_seat"]
        self.assertLessEqual(worst[0], ordinary[0])
        self.assertLessEqual(worst[1], ordinary[1])
        self.assertAlmostEqual(sum(ordinary), 0)
        env = LeducPoker()
        env.reset(cards=(LC.JACK_0, LC.QUEEN_0, LC.KING_0))
        policy = NeuralPolicy(PolicyConfig(game="leduc"), seed=4)
        self.assertEqual(set(policy.action_probabilities(env.observe(0))), {LA.CHECK, LA.BET})


if __name__ == "__main__":
    unittest.main()
