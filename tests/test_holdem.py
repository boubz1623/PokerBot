"""Fixed-limit Hold'em rules, information boundaries, and hand values."""

import unittest

from src.env.holdem_poker import Action as A, Card, HoldemPoker, Suit, best_hand, evaluate_five
from src.evaluation.holdem_random_vs_random import simulate


SUITS = {suit.value: suit for suit in Suit}
RANKS = {symbol: rank for rank, symbol in enumerate("23456789TJQKA", 2)}


def cards(spec: str) -> tuple[Card, ...]:
    return tuple(Card(RANKS[token[0]], SUITS[token[1]]) for token in spec.split())


WINNING_DEAL = cards("Ts 2c 9c 8c Ah Kd Qh Jc 3s")
TIED_DEAL = cards("2c 3d 4c 5d Ah Kh Qh Jh Th")


class HoldemHandTests(unittest.TestCase):
    def test_five_card_categories_and_wheel(self):
        examples = (
            "As Kd Qh Jc 9s",  # high card
            "As Ad Qh Jc 9s",  # pair
            "As Ad Qh Qc 9s",  # two pair
            "As Ad Ah Jc 9s",  # three of a kind
            "As Kd Qh Jc Ts",  # straight
            "As Js 8s 5s 2s",  # flush
            "As Ad Ah Jc Js",  # full house
            "As Ad Ah Ac 9s",  # four of a kind
            "As Ks Qs Js Ts",  # straight flush
        )
        for category, spec in enumerate(examples):
            self.assertEqual(evaluate_five(cards(spec))[0], category, spec)
        self.assertEqual(evaluate_five(cards("As 2d 3h 4c 5s")), (4, 5))
        self.assertEqual(evaluate_five(cards("As 2s 3s 4s 5s")), (8, 5))
        self.assertGreater(evaluate_five(cards("Ks Kd Ah 9c 2s")),
                           evaluate_five(cards("Ks Kd Qh 9c 2s")))
        self.assertEqual(best_hand(cards("As Ks Qs Js Ts 2c 3d")), (8, 14))

    def test_blinds_big_blind_option_reveal_and_rotating_button(self):
        env = HoldemPoker()
        first = env.reset(cards=WINNING_DEAL)
        self.assertEqual((env.button, env.current_player, env.contributions, env.pot),
                         (0, 0, (1, 2), 3))
        self.assertEqual(first.hole_cards, WINNING_DEAL[:2])
        self.assertEqual(first.community_cards, ())
        self.assertEqual(first.to_call, 1)
        self.assertEqual(first.legal_actions, (A.FOLD, A.CALL, A.RAISE))
        self.assertEqual(env.observe(1).hole_cards, WINNING_DEAL[2:4])
        self.assertEqual(env.observe(1).legal_actions, ())
        env.step(A.CALL)
        self.assertEqual(env.legal_actions, (A.CHECK, A.RAISE))
        env.step(A.CHECK)
        self.assertEqual((env.round, env.current_player, env.contributions), (1, 1, (2, 2)))
        self.assertEqual(env.observe(0).community_cards, WINNING_DEAL[4:7])
        for expected_round, visible in ((2, 4), (3, 5)):
            env.step(A.CHECK)
            env.step(A.CHECK)
            self.assertEqual(env.round, expected_round)
            self.assertEqual(len(env.observe(0).community_cards), visible)
        env.step(A.CHECK)
        env.step(A.CHECK)
        self.assertTrue(env.terminal)
        self.assertEqual(env.rewards, (2, -2))
        self.assertEqual(env.reset(cards=WINNING_DEAL).player, 1)
        self.assertEqual((env.button, env.contributions, env.current_player), (1, (2, 1), 1))

    def test_raise_caps_and_fold_payoff(self):
        env = HoldemPoker()
        env.reset(cards=WINNING_DEAL, button=0)
        for action in (A.RAISE, A.RAISE, A.RAISE):
            env.step(action)
        self.assertEqual(env.contributions, (8, 6))
        self.assertEqual(env.legal_actions, (A.FOLD, A.CALL))
        with self.assertRaises(ValueError):
            env.step(A.RAISE)
        env.step(A.CALL)
        self.assertEqual((env.round, env.pot), (1, 16))
        for action in (A.BET, A.RAISE, A.RAISE, A.RAISE):
            env.step(action)
        self.assertEqual(env.legal_actions, (A.FOLD, A.CALL))
        env.step(A.FOLD)
        self.assertEqual(env.rewards, (14, -14))
        self.assertEqual(len(env.community_cards), 3)
        self.assertEqual(env.legal_actions, ())

    def test_big_blind_can_raise_after_small_blind_calls(self):
        env = HoldemPoker()
        env.reset(cards=WINNING_DEAL, button=1)
        self.assertEqual((env.current_player, env.contributions), (1, (2, 1)))
        env.step(A.CALL)
        self.assertEqual((env.current_player, env.legal_actions),
                         (0, (A.CHECK, A.RAISE)))
        env.step(A.RAISE)
        self.assertEqual((env.contributions, env.current_player, env.to_call),
                         ((4, 2), 1, 2))
        env.step(A.CALL)
        self.assertEqual((env.round, env.contributions, env.current_player),
                         (1, (4, 4), 0))

    def test_turn_river_bet_size_raise_cap_and_split(self):
        env = HoldemPoker()
        env.reset(cards=TIED_DEAL, button=0)
        for action in (A.CALL, A.CHECK, A.CHECK, A.CHECK):
            env.step(action)
        self.assertEqual((env.round, env.bet_size, env.raise_cap), (2, 4, 4))
        for action in (A.BET, A.RAISE, A.RAISE, A.RAISE, A.RAISE):
            env.step(action)
        self.assertEqual(env.legal_actions, (A.FOLD, A.CALL))
        env.step(A.CALL)
        self.assertEqual(env.round, 3)
        env.step(A.CHECK)
        env.step(A.CHECK)
        self.assertEqual(env.rewards, (0, 0))

    def test_invalid_actions_do_not_change_hand_and_seed_repeats_deal(self):
        env = HoldemPoker(seed=17)
        with self.assertRaises(RuntimeError):
            env.observe(0)
        with self.assertRaises(RuntimeError):
            env.step(A.CALL)
        first = env.reset(button=0)
        snapshot = (env.history, env.contributions, env.current_player)
        with self.assertRaises(ValueError):
            env.step(A.CHECK)
        self.assertEqual((env.history, env.contributions, env.current_player), snapshot)
        second = HoldemPoker(seed=17).reset(button=0)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            env.reset(cards=WINNING_DEAL[:8])
        with self.assertRaises(ValueError):
            env.reset(cards=WINNING_DEAL[:8] + (WINNING_DEAL[0],))
        self.assertEqual((env.history, env.contributions, env.current_player), snapshot)

    def test_seeded_random_play_terminates_and_is_zero_sum(self):
        report = simulate(games=200, seed=42)
        self.assertEqual(report, simulate(games=200, seed=42))
        self.assertEqual(report["zero_sum_checks_passed"], 200)
        self.assertEqual(sum(report["terminal_counts"].values()), 200)
        self.assertEqual(report["button_counts"], {"0": 100, "1": 100})
        self.assertAlmostEqual(sum(report["average_net_chips"]), 0)


if __name__ == "__main__":
    unittest.main()
