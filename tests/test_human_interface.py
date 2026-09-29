"""Browser API behavior, including private cards and session scoring."""

import unittest

from src.interface.app import create_app


class FirstLegalAgent:
    def act(self, observation):
        return observation.legal_actions[0]


class HumanInterfaceTests(unittest.TestCase):
    def setUp(self):
        app = create_app(policy=FirstLegalAgent(), seed=42)
        app.testing = True
        self.client = app.test_client()
        self.state = self.client.get("/api/state").get_json()
        self.headers = {"X-CSRF-Token": self.state["csrf_token"]}

    def action(self, name, state=None):
        state = state or self.state
        return self.client.post("/api/action", json={
            "action": name, "hand_number": state["hand_number"], "turn": state["turn"]
        }, headers=self.headers)

    def test_hidden_card_legal_actions_and_showdown(self):
        self.assertIsNone(self.state["ai_card"])
        self.assertEqual(self.state["legal_actions"], ["check", "bet"])
        self.assertEqual(self.action("fold").status_code, 400)
        response = self.action("check")
        self.assertEqual(response.status_code, 200)
        finished = response.get_json()
        self.assertTrue(finished["terminal"])
        self.assertIsNotNone(finished["ai_card"])
        self.assertEqual(finished["hands_completed"], 1)
        self.assertEqual(finished["net_chips"], finished["result"])
        self.assertEqual(self.action("check").status_code, 409)

    def test_fold_keeps_ai_card_hidden_and_next_hand_switches_seat(self):
        finished = self.action("bet").get_json()
        self.assertTrue(finished["terminal"])
        self.assertIsNone(finished["ai_card"])
        self.assertEqual(finished["history"][-1], {"actor": "AI", "action": "fold"})
        self.assertEqual(finished["result"], 1)
        next_hand = self.client.post("/api/new-hand", json={
            "hand_number": finished["hand_number"]
        }, headers=self.headers).get_json()
        self.assertEqual(next_hand["human_seat"], 1)
        self.assertEqual(next_hand["hand_number"], 2)
        self.assertEqual(next_hand["net_chips"], 1)
        self.assertEqual(next_hand["history"], [{"actor": "AI", "action": "check"}])
        self.assertIsNone(next_hand["ai_card"])

    def test_rejects_stale_or_unsigned_actions(self):
        self.assertEqual(self.client.post("/api/action", json={
            "action": "check", "hand_number": 1, "turn": 0
        }).status_code, 400)
        stale = dict(self.state, turn=99)
        self.assertEqual(self.action("check", stale).status_code, 409)
        self.assertFalse(self.client.get("/api/state").get_json()["terminal"])


if __name__ == "__main__":
    unittest.main()
