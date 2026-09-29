"""Hold'em browser API behavior: private cards, multi-street progression,
CSRF/staleness checks, and session scoring."""

import unittest

from src.evaluation.holdem_benchmark import FixedAgent
from src.interface.holdem_app import create_app


class HoldemInterfaceTests(unittest.TestCase):
    def setUp(self):
        # call_check never folds or raises, so a scripted human check/call
        # sequence reliably reaches showdown across all four streets --
        # useful for exercising the full state machine deterministically.
        app = create_app(policy=FixedAgent("call_check", seed=1), seed=42)
        app.testing = True
        self.client = app.test_client()
        self.state = self.client.get("/api/state").get_json()
        self.headers = {"X-CSRF-Token": self.state["csrf_token"]}

    def action(self, name, state=None):
        state = state or self.state
        return self.client.post("/api/action", json={
            "action": name, "hand_number": state["hand_number"], "turn": state["turn"]
        }, headers=self.headers)

    def _play_to_showdown(self):
        """Both sides check/call every street; returns the final state."""
        state = self.state
        while not state["terminal"]:
            move = "check" if "check" in state["legal_actions"] else "call"
            response = self.action(move, state)
            self.assertEqual(response.status_code, 200)
            state = response.get_json()
        return state

    def test_initial_state_hides_ai_cards_and_deals_two_hole_cards_each(self):
        self.assertIsNone(self.state["ai_hole_cards"])
        self.assertEqual(len(self.state["human_hole_cards"]), 2)
        self.assertEqual(self.state["community_cards"], [])
        self.assertEqual(self.state["round"], "Preflop")
        self.assertTrue(self.state["legal_actions"])

    def test_streets_progress_and_community_cards_accumulate(self):
        state = self.state
        community_counts = []
        while not state["terminal"]:
            community_counts.append(len(state["community_cards"]))
            move = "check" if "check" in state["legal_actions"] else "call"
            state = self.action(move, state).get_json()
        # Community card count must only take the legal Hold'em values
        # (0 preflop, 3 flop, 4 turn, 5 river) and never shrink.
        self.assertTrue(all(count in (0, 3, 4, 5) for count in community_counts))
        self.assertEqual(community_counts, sorted(community_counts))

    def test_showdown_reveals_ai_cards_and_categories(self):
        finished = self._play_to_showdown()
        self.assertTrue(finished["terminal"])
        self.assertIsNotNone(finished["ai_hole_cards"])
        self.assertEqual(len(finished["ai_hole_cards"]), 2)
        self.assertEqual(len(finished["community_cards"]), 5)
        self.assertIsNotNone(finished["human_hand_category"])
        self.assertIsNotNone(finished["ai_hand_category"])
        self.assertFalse(finished["folded"])
        self.assertEqual(finished["net_chips"], finished["result"])
        self.assertEqual(finished["hands_completed"], 1)

    def test_fold_keeps_ai_cards_hidden_and_next_hand_keeps_seat_but_flips_button(self):
        starting_seat = self.state["human_seat"]
        starting_button = self.state["is_button"]
        finished = self.action("fold").get_json()
        self.assertTrue(finished["terminal"])
        self.assertIsNone(finished["ai_hole_cards"])
        self.assertTrue(finished["folded"])
        self.assertEqual(finished["history"][-1]["action"], "fold")
        next_hand = self.client.post("/api/new-hand", json={
            "hand_number": finished["hand_number"]
        }, headers=self.headers).get_json()
        # human_seat itself is fixed; the environment's own reset() alternates
        # who holds the button every hand, so the human's role (button vs big
        # blind) should flip instead.
        self.assertEqual(next_hand["human_seat"], starting_seat)
        self.assertEqual(next_hand["is_button"], not starting_button)
        self.assertEqual(next_hand["hand_number"], 2)

    def test_human_role_alternates_between_button_and_big_blind_across_hands(self):
        # This is the scenario the bug hid: the big blind is the only seat
        # that can ever see a preflop check (after the button just calls).
        # If human_seat and the button moved in lockstep, the human would
        # always be the button and this would never be observed.
        seen_button_values = set()
        state = self.state
        for _ in range(4):
            seen_button_values.add(state["is_button"])
            while not state["terminal"]:
                move = "check" if "check" in state["legal_actions"] else "call"
                state = self.action(move, state).get_json()
            state = self.client.post("/api/new-hand", json={
                "hand_number": state["hand_number"]
            }, headers=self.headers).get_json()
        self.assertEqual(seen_button_values, {True, False})

    def test_rejects_stale_or_unsigned_actions(self):
        self.assertEqual(self.client.post("/api/action", json={
            "action": "call", "hand_number": 1, "turn": 0
        }).status_code, 400)
        stale = dict(self.state, turn=99)
        self.assertEqual(self.action("call", stale).status_code, 409)
        self.assertFalse(self.client.get("/api/state").get_json()["terminal"])

    def test_illegal_action_is_rejected(self):
        illegal = next(name for name in ("check", "bet", "fold", "call", "raise")
                       if name not in self.state["legal_actions"])
        self.assertEqual(self.action(illegal).status_code, 400)

    def test_bet_size_matches_street(self):
        # Preflop/flop bets are 2 chips, turn/river are 4 -- confirmed via
        # the reported bet_size field across a full check/call hand.
        state = self.state
        seen = {}
        while not state["terminal"]:
            seen[state["round"]] = state["bet_size"]
            move = "check" if "check" in state["legal_actions"] else "call"
            state = self.action(move, state).get_json()
        self.assertEqual(seen.get("Preflop"), 2)
        self.assertEqual(seen.get("Flop"), 2)
        if "Turn" in seen:
            self.assertEqual(seen["Turn"], 4)
        if "River" in seen:
            self.assertEqual(seen["River"], 4)

    def test_requires_holdem_checkpoint(self):
        from pathlib import Path
        import tempfile

        from src.agents.neural_policy import NeuralPolicy, PolicyConfig

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kuhn.pt"
            NeuralPolicy(PolicyConfig(game="kuhn"), seed=1).save(path)
            with self.assertRaises(ValueError):
                create_app(checkpoint=path)


if __name__ == "__main__":
    unittest.main()
