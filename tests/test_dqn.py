from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from src.agents.dqn_agent import DQNAgent, DQNConfig, bellman_targets
from src.env.kuhn_poker import Action as A, Card as C, KuhnPoker
from src.evaluation.evaluate import evaluate, exact_vs_random
from src.rl.encoding import HISTORIES, encode
from src.rl.replay_buffer import ReplayBuffer, Transition
from src.training.train_dqn import epsilon_at, train
from src.training.transitions import advance_opponent, learner_step


class FixedAgent:
    def __init__(self, action):
        self.action = action

    def act(self, observation):
        return self.action


class FixedQ(nn.Module):
    def forward(self, states):
        return torch.tensor([1000.0, 2000.0, -1.0, 2.0]).expand(len(states), -1)


class DQNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_encoding_distinguishes_all_information_sets(self):
        states = set()
        env = KuhnPoker()
        for card in C:
            other = next(c for c in C if c != card)
            for history in HISTORIES:
                seat = len(history) % 2
                env.reset(cards=(card, other) if seat == 0 else (other, card))
                for action in history:
                    env.step(action)
                state = encode(env.observe(seat))
                self.assertEqual(state.shape, (9,))
                self.assertEqual(state.dtype, np.float32)
                self.assertEqual(state.sum(), 3)
                states.add(tuple(state))
        self.assertEqual(len(states), 12)
        a = encode(env.reset(cards=(C.JACK, C.QUEEN)))
        b = encode(env.reset(cards=(C.JACK, C.KING)))
        np.testing.assert_array_equal(a, b)

    def test_learner_transition_waits_for_opponent(self):
        env = KuhnPoker()
        env.reset(cards=(C.KING, C.JACK))
        transition = learner_step(env, 0, A.CHECK, FixedAgent(A.BET))
        self.assertFalse(transition.done)
        self.assertEqual(transition.reward, 0)
        self.assertEqual(env.current_player, 0)
        self.assertEqual(env.history, (A.CHECK, A.BET))
        np.testing.assert_array_equal(transition.next_state, encode(env.observe(0)))
        np.testing.assert_array_equal(transition.next_legal_mask, [False, False, True, True])
        terminal = learner_step(env, 0, A.CALL, FixedAgent(A.CHECK))
        self.assertTrue(terminal.done)
        self.assertEqual(terminal.reward, 2)
        self.assertFalse(terminal.next_legal_mask.any())

    def test_terminal_opponent_response_and_seat_one_perspective(self):
        env = KuhnPoker()
        env.reset(cards=(C.JACK, C.KING))
        transition = learner_step(env, 0, A.BET, FixedAgent(A.FOLD))
        self.assertTrue(transition.done)
        self.assertEqual(transition.reward, 1)
        env.reset(cards=(C.JACK, C.KING))
        advance_opponent(env, 1, FixedAgent(A.CHECK))
        transition = learner_step(env, 1, A.BET, FixedAgent(A.CALL))
        self.assertTrue(transition.done)
        self.assertEqual(transition.reward, 2)
        env.reset(cards=(C.JACK, C.KING))
        advance_opponent(env, 1, FixedAgent(A.BET))
        self.assertEqual(learner_step(env, 1, A.FOLD, FixedAgent(A.CHECK)).reward, -1)

    def test_masked_bellman_target_and_terminal_no_bootstrap(self):
        values = bellman_targets(FixedQ(), torch.tensor([0.0, -2.0]),
                                 torch.zeros(2, 9), torch.tensor([False, True]),
                                 torch.tensor([[False, False, True, True], [False] * 4]), 0.5)
        torch.testing.assert_close(values, torch.tensor([1.0, -2.0]))
        self.assertTrue(torch.isfinite(values).all())

    def test_epsilon_greedy_never_selects_illegal_actions(self):
        agent = DQNAgent(seed=1)
        with torch.no_grad():
            for p in agent.online.parameters():
                p.zero_()
            agent.online.layers[-1].bias.copy_(torch.tensor([1000., 2000., -1., 2.]))
        env = KuhnPoker()
        env.reset()
        env.step(A.BET)
        obs = env.observe(1)
        self.assertEqual(agent.act(obs), A.CALL)
        choices = {agent.act(obs, epsilon=1.0) for _ in range(100)}
        self.assertEqual(choices, {A.FOLD, A.CALL})

    def test_replay_capacity_copies_and_seeded_sampling(self):
        buffers = [ReplayBuffer(2, seed=2), ReplayBuffer(2, seed=2)]
        state = np.zeros(9, dtype=np.float32)
        for reward in (1, 2, 3):
            for buffer in buffers:
                buffer.push(Transition(state, 0, reward, state, True, np.zeros(4, dtype=bool)))
        state[:] = 99
        self.assertEqual(len(buffers[0]), 2)
        samples = [b.sample(2) for b in buffers]
        self.assertEqual([t.reward for t in samples[0]], [t.reward for t in samples[1]])
        self.assertEqual({t.reward for t in samples[0]}, {2, 3})
        self.assertEqual(samples[0][0].state.sum(), 0)

    def test_learning_target_sync_and_checkpoint_roundtrip(self):
        agent = DQNAgent(DQNConfig(target_update_steps=2), seed=5)
        env = KuhnPoker()
        obs = env.reset(cards=(C.JACK, C.KING))
        transition = learner_step(env, 0, A.BET, FixedAgent(A.FOLD))
        before = [p.clone() for p in agent.target.parameters()]
        loss = agent.learn([transition] * 4)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, agent.online.parameters())))
        for old, current in zip(before, agent.target.parameters()):
            torch.testing.assert_close(old, current)
        self.assertTrue(all(p.grad is None for p in agent.target.parameters()))
        agent.learn([transition] * 4)
        for online, target in zip(agent.online.parameters(), agent.target.parameters()):
            torch.testing.assert_close(online, target)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.pt"
            agent.save(path, episode=12)
            restored = DQNAgent.load(path)
            np.testing.assert_array_equal(agent.q_values(obs), restored.q_values(obs))
            self.assertEqual(restored.updates, 2)
            # Optimizer state also round-trips: same batch => same next update.
            agent.learn([transition] * 4)
            restored.learn([transition] * 4)
            np.testing.assert_array_equal(agent.q_values(obs), restored.q_values(obs))

    def test_exact_evaluation_known_policy(self):
        # Check whenever possible, fold otherwise. Seat 0 earns -1/2;
        # seat 1 earns -1/2. Uncontested showdowns average zero.
        class Passive:
            def act(self, observation):
                return A.CHECK if A.CHECK in observation.legal_actions else A.FOLD
        exact = exact_vs_random(Passive())
        self.assertEqual(exact["by_seat"], [-0.5, -0.5])
        sampled = evaluate(Passive(), games_per_seat=2000, seed=12)
        self.assertAlmostEqual(sampled["mean_reward"], -0.5, delta=0.06)

    def test_short_training_is_reproducible_and_creates_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = []
            for run in ("a", "b"):
                reports.append(train(episodes=12, seed=3, eval_every=6,
                                     eval_games_per_seat=4, batch_size=2, warmup=2,
                                     capacity=20, output=root / run,
                                     checkpoint_dir=root / run / "checkpoints"))
                self.assertTrue((root / run / "learning_curves.png").is_file())
                self.assertTrue((root / run / "checkpoints/agent_12.pt").is_file())
            self.assertEqual(reports[0], reports[1])
        self.assertEqual(epsilon_at(1, 100), 1.0)
        self.assertAlmostEqual(epsilon_at(101, 100), 0.05)


if __name__ == "__main__":
    unittest.main()
