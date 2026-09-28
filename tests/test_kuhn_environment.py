import itertools
import unittest
from dataclasses import fields

from src.agents.random_agent import RandomAgent
from src.env.kuhn_poker import Action as A, Card as C, KuhnPoker, Observation
from src.evaluation.random_vs_random import simulate


class KuhnTests(unittest.TestCase):
    def test_all_deals_and_terminal_histories(self):
        paths = [((A.CHECK, A.CHECK), (1, 1), None),
                 ((A.BET, A.FOLD), (2, 1), 0),
                 ((A.BET, A.CALL), (2, 2), None),
                 ((A.CHECK, A.BET, A.FOLD), (1, 2), 1),
                 ((A.CHECK, A.BET, A.CALL), (2, 2), None)]
        expectation = 0
        for cards in itertools.permutations(C, 2):
            for path, chips, fold_winner in paths:
                with self.subTest(cards=cards, path=path):
                    env = KuhnPoker()
                    env.reset(cards=cards)
                    for turn, action in enumerate(path):
                        self.assertEqual(env.current_player, turn % 2)
                        self.assertFalse(env.terminal)
                        reward = env.step(action)
                        if turn < len(path) - 1:
                            self.assertEqual(reward, (0, 0))
                    winner = fold_winner if fold_winner is not None else int(cards[1] > cards[0])
                    amount = chips[1 - winner]
                    expected = (amount, -amount) if winner == 0 else (-amount, amount)
                    self.assertEqual(reward, expected)
                    self.assertEqual(env.contributions, chips)
                    self.assertEqual(env.pot, sum(chips))
                    self.assertTrue(env.terminal)
                    self.assertIsNone(env.current_player)
                    self.assertEqual(env.legal_actions, ())
                    with self.assertRaises(RuntimeError):
                        env.step(A.CHECK)
                    expectation += reward[0] * (0.5 ** len(path)) / 6
        self.assertAlmostEqual(expectation, 0.125)

    def test_legal_actions_and_rejected_actions_do_not_mutate(self):
        cases = [((), (A.CHECK, A.BET)),
                 ((A.CHECK,), (A.CHECK, A.BET)),
                 ((A.BET,), (A.FOLD, A.CALL)),
                 ((A.CHECK, A.BET), (A.FOLD, A.CALL))]
        for history, legal in cases:
            env = KuhnPoker()
            env.reset(cards=(C.JACK, C.KING))
            for action in history:
                env.step(action)
            self.assertEqual(env.legal_actions, legal)
            before = env.observe(env.current_player)
            for action in [a for a in A if a not in legal] + [99, "bet", None]:
                with self.assertRaises(ValueError):
                    env.step(action)
                self.assertEqual(env.observe(env.current_player), before)

    def test_private_observation(self):
        env = KuhnPoker()
        first = env.reset(cards=(C.JACK, C.QUEEN))
        second = env.reset(cards=(C.JACK, C.KING))
        self.assertEqual(first, second)
        self.assertEqual(env.observe(1).legal_actions, ())
        self.assertEqual({f.name for f in fields(Observation)},
                         {"player", "card", "history", "contributions", "pot", "legal_actions", "terminal"})

    def test_reset_and_dealing(self):
        env = KuhnPoker(1)
        deals = set()
        for _ in range(100):
            env.reset()
            pair = (env.observe(0).card, env.observe(1).card)
            self.assertNotEqual(*pair)
            deals.add(pair)
            env.step(A.BET)
            env.step(A.FOLD)
        self.assertEqual(len(deals), 6)
        obs = env.reset()
        self.assertEqual(obs.history, ())
        self.assertEqual(obs.contributions, (1, 1))
        self.assertEqual(env.rewards, (0, 0))
        self.assertFalse(env.terminal)
        self.assertEqual(env.current_player, 0)

    def test_lifecycle_and_invalid_deals(self):
        env = KuhnPoker()
        with self.assertRaises(RuntimeError):
            env.step(A.BET)
        with self.assertRaises(RuntimeError):
            env.observe(0)
        for cards in [(C.JACK, C.JACK), (C.JACK,), (0, 9)]:
            with self.assertRaises(ValueError):
                env.reset(cards=cards)
        env.reset()
        with self.assertRaises(ValueError):
            env.observe(2)
        with self.assertRaises(ValueError):
            RandomAgent().act(env.observe(1))

    def test_reproducibility(self):
        self.assertEqual(simulate(1000, 9), simulate(1000, 9))
        env = KuhnPoker()
        self.assertEqual(env.reset(seed=7), env.reset(seed=7))


if __name__ == "__main__":
    unittest.main()
