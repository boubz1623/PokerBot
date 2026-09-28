import itertools
import unittest

from src.env.leduc_poker import Action as A, Card as C, LeducPoker
from src.rl.leduc_encoding import encode, legal_mask, STATE_SIZE


class LeducTests(unittest.TestCase):
    def test_private_information_reveal_and_raise_cap(self):
        env = LeducPoker()
        first = env.reset(cards=(C.JACK_0, C.QUEEN_0, C.KING_0))
        self.assertIsNone(first.public_card)
        self.assertEqual(first, env.reset(cards=(C.JACK_0, C.KING_1, C.QUEEN_1)))
        self.assertEqual(env.legal_actions, (A.CHECK, A.BET))
        env.step(A.BET)
        self.assertEqual(env.legal_actions, (A.FOLD, A.CALL, A.RAISE))
        env.step(A.RAISE)
        self.assertEqual(env.contributions, (3, 5))
        self.assertEqual(env.legal_actions, (A.FOLD, A.CALL))
        with self.assertRaises(ValueError):
            env.step(A.RAISE)
        env.step(A.CALL)
        self.assertEqual(env.contributions, (5, 5))
        self.assertEqual(env.round, 1)
        self.assertEqual(env.current_player, 0)
        self.assertEqual(env.observe(0).public_card, C.QUEEN_1)
        self.assertEqual(len(encode(env.observe(0))), STATE_SIZE)
        self.assertEqual(legal_mask(env.observe(0)).sum(), 2)

    def test_pair_showdown_fold_and_tie(self):
        env = LeducPoker()
        env.reset(cards=(C.JACK_0, C.KING_0, C.JACK_1))
        for action in (A.CHECK, A.CHECK, A.BET, A.CALL):
            env.step(action)
        self.assertEqual(env.rewards, (5, -5))
        env.reset(cards=(C.JACK_0, C.JACK_1, C.KING_0))
        for action in (A.CHECK, A.CHECK, A.CHECK, A.CHECK):
            env.step(action)
        self.assertEqual(env.rewards, (0, 0))
        env.reset(cards=(C.JACK_0, C.QUEEN_0, C.KING_0))
        env.step(A.BET)
        env.step(A.FOLD)
        self.assertEqual(env.rewards, (1, -1))

    def test_full_tree_leaf_count_and_zero_sum(self):
        leaves = 0
        def visit(env, actions):
            nonlocal leaves
            if env.terminal:
                # A public card is pre-sampled by this simulator, but is not
                # drawn in the game tree when a player folds in round one.
                leaves += .25 if env.round == 0 else 1
                self.assertAlmostEqual(sum(env.rewards), 0)
                return
            for action in env.legal_actions:
                clone = LeducPoker()
                clone.reset(cards=env._cards)
                for past in actions:
                    clone.step(past)
                clone.step(action)
                visit(clone, actions + (action,))
        for cards in itertools.permutations(C, 3):
            env = LeducPoker()
            env.reset(cards=cards)
            visit(env, ())
        self.assertEqual(leaves, 5520)


if __name__ == "__main__":
    unittest.main()
