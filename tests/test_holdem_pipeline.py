"""Hold'em model inputs, paired evaluation, and independent replay."""

import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.agents.neural_policy import NeuralPolicy, PolicyConfig
from src.env.holdem_poker import Action, Card, DECK, HoldemPoker, Suit
from src.evaluation.holdem_benchmark import (FixedAgent, benchmark,
                                             _apply_control_variate,
                                             _showdown_equity_baseline)
from src.evaluation.holdem_coverage import analyze, _street_and_aggression
from src.rl import holdem_encoding
from src.training.train_holdem_deep_cfr import HoldemDeepCFRTrainer


class HoldemPipelineTests(unittest.TestCase):
    def test_encoding_hides_opponent_and_future_cards(self):
        env = HoldemPoker()
        first = env.reset(cards=DECK[:9], button=0)
        changed = (*DECK[:2], *DECK[9:11], *DECK[11:16])
        second = env.reset(cards=changed, button=0)
        self.assertTrue(np.array_equal(holdem_encoding.encode(first),
                                       holdem_encoding.encode(second)))
        self.assertEqual(holdem_encoding.encode(first).shape,
                         (holdem_encoding.STATE_SIZE,))
        self.assertEqual(holdem_encoding.legal_mask(first).sum(), 3)

    def test_encoding_reveals_only_current_board(self):
        env = HoldemPoker()
        env.reset(cards=DECK[:9], button=0)
        env.step(Action.CALL)
        env.step(Action.CHECK)
        flop = env.observe(env.current_player)
        self.assertEqual(holdem_encoding.encode(flop)[52:104].sum(), 3)
        self.assertEqual(holdem_encoding.encode(flop)[104:208].sum(), 0)

    def test_paired_benchmark_is_reproducible(self):
        first = benchmark(FixedAgent("call_check"), pairs=8, seed=11,
                          baselines=("call_check",))
        second = benchmark(FixedAgent("call_check"), pairs=8, seed=11,
                           baselines=("call_check",))
        self.assertEqual(first, second)
        row = first["results"]["call_check"]
        self.assertEqual(row["hands"], 16)
        self.assertEqual(row["by_candidate_seat"][0],
                         row["by_candidate_seat"][1])

    def test_showdown_equity_baseline_reflects_the_known_winner(self):
        # Ts 2c / 9c 8c / Ah Kd Qh Jc 3s: player 0 (Ts, 2c) makes a
        # broadway (Ace-high) straight with the board; player 1 (9c, 8c)
        # only has ace-high -- player 0 clearly wins this exact showdown.
        winning = (Card(10, Suit.SPADES), Card(2, Suit.CLUBS),
                  Card(9, Suit.CLUBS), Card(8, Suit.CLUBS),
                  Card(14, Suit.HEARTS), Card(13, Suit.DIAMONDS),
                  Card(12, Suit.HEARTS), Card(11, Suit.CLUBS),
                  Card(3, Suit.SPADES))
        self.assertEqual(_showdown_equity_baseline(winning, 0), 1)
        self.assertEqual(_showdown_equity_baseline(winning, 1), -1)

    def test_showdown_equity_baseline_is_zero_on_a_tie(self):
        tied = (Card(2, Suit.CLUBS), Card(3, Suit.DIAMONDS),
               Card(4, Suit.CLUBS), Card(5, Suit.DIAMONDS),
               Card(14, Suit.HEARTS), Card(13, Suit.HEARTS),
               Card(12, Suit.HEARTS), Card(11, Suit.HEARTS),
               Card(10, Suit.HEARTS))
        self.assertEqual(_showdown_equity_baseline(tied, 0), 0)
        self.assertEqual(_showdown_equity_baseline(tied, 1), 0)

    def test_apply_control_variate_preserves_the_mean_exactly(self):
        values = [3.0, -1.5, 4.25, 0.0, -2.75, 6.0]
        controls = [1, -1, 0, 1, -1, 0]
        corrected = _apply_control_variate(values, controls)
        self.assertAlmostEqual(sum(corrected) / len(corrected),
                               sum(values) / len(values), places=12)

    def test_benchmark_control_variate_matches_raw_mean_and_reduces_ci_width(self):
        candidate = FixedAgent("hand_aware", seed=1)
        raw = benchmark(candidate, pairs=300, seed=7, baselines=("random",))
        corrected = benchmark(candidate, pairs=300, seed=7, baselines=("random",),
                              use_control_variate=True)
        raw_row, corrected_row = raw["results"]["random"], corrected["results"]["random"]
        self.assertAlmostEqual(raw_row["net_chips_per_hand"],
                               corrected_row["net_chips_per_hand"], places=9)
        raw_width = raw_row["approx_95_percent_ci"][1] - raw_row["approx_95_percent_ci"][0]
        corrected_width = (corrected_row["approx_95_percent_ci"][1] -
                          corrected_row["approx_95_percent_ci"][0])
        self.assertLess(corrected_width, raw_width)
        self.assertTrue(corrected["use_control_variate"])
        self.assertFalse(raw["use_control_variate"])

    def test_hand_aware_and_checkpoint_opponents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old_policy.pt"
            NeuralPolicy(PolicyConfig(game="holdem"), seed=7).save(path)
            report = benchmark(FixedAgent("hand_aware"), pairs=2, seed=9,
                               baselines=("hand_aware",),
                               opponent_checkpoints=(path,))
            self.assertEqual(len(report["results"]), 2)
            self.assertTrue(all(row["hands"] == 4 for row in report["results"].values()))

    def test_training_state_resumes_exact_iteration_sequence(self):
        settings = {"traversals_per_player": 2, "value_steps": 2, "batch_size": 8}
        uninterrupted = HoldemDeepCFRTrainer(seed=7, reservoir_capacity=50,
                                               hidden_size=16)
        interrupted = HoldemDeepCFRTrainer(seed=7, reservoir_capacity=50,
                                             hidden_size=16)
        uninterrupted.step(**settings)
        uninterrupted.step(**settings)
        interrupted.step(**settings)
        memory_state = interrupted.strategy_memory._rng.getstate()
        interrupted.fit_snapshot_policy(steps=2, batch_size=8)
        self.assertEqual(interrupted.strategy_memory._rng.getstate(), memory_state)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            interrupted.save_training_state(path, settings=settings)
            resumed, saved_settings = HoldemDeepCFRTrainer.load_training_state(path)
            self.assertEqual(saved_settings, settings)
            resumed.step(**settings)
        self.assertEqual(uninterrupted.iterations, resumed.iterations)
        self.assertEqual(uninterrupted._rng.getstate(), resumed._rng.getstate())
        for seat in (0, 1):
            for key, expected in uninterrupted.models[seat].network.state_dict().items():
                self.assertTrue(torch.equal(expected,
                                            resumed.models[seat].network.state_dict()[key]))
            self.assertEqual(uninterrupted.advantages[seat].seen,
                             resumed.advantages[seat].seen)
        self.assertEqual(uninterrupted.strategy_memory.seen,
                         resumed.strategy_memory.seen)

    def test_opponent_exploration_rejects_out_of_range_values(self):
        for invalid in (-0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                HoldemDeepCFRTrainer(seed=1, opponent_exploration=invalid)

    def test_opponent_exploration_zero_matches_default_traversal(self):
        # Explicit 0.0 must reproduce the exact prior on-policy code path:
        # same RNG draws, same advantage/strategy samples, no importance
        # weighting applied.
        baseline = HoldemDeepCFRTrainer(seed=9, reservoir_capacity=200, hidden_size=8)
        explicit_zero = HoldemDeepCFRTrainer(seed=9, reservoir_capacity=200,
                                             hidden_size=8, opponent_exploration=0.0)
        settings = {"traversals_per_player": 5, "value_steps": 2, "batch_size": 8}
        baseline.step(**settings)
        explicit_zero.step(**settings)
        self.assertEqual(baseline.decision_visits, explicit_zero.decision_visits)
        self.assertEqual(baseline._rng.getstate(), explicit_zero._rng.getstate())
        for seat in (0, 1):
            left, right = baseline.advantages[seat].items, explicit_zero.advantages[seat].items
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                np.testing.assert_array_equal(a.targets, b.targets)

    def test_opponent_exploration_reaches_more_raise_heavy_lines(self):
        # Off-policy opponent sampling should surface more advantage samples
        # from lines with several bet/raise actions already in the current
        # street -- the coverage gap the earlier ablation and coverage
        # diagnostics flagged as sparse under pure on-policy sampling.
        settings = {"traversals_per_player": 150, "value_steps": 1, "batch_size": 8}
        on_policy = HoldemDeepCFRTrainer(seed=21, reservoir_capacity=100_000, hidden_size=8)
        off_policy = HoldemDeepCFRTrainer(seed=21, reservoir_capacity=100_000, hidden_size=8,
                                          opponent_exploration=0.3)
        on_policy.step(**settings)
        off_policy.step(**settings)

        def raise_heavy_fraction(trainer):
            states = np.stack([item.state for seat in (0, 1)
                               for item in trainer.advantages[seat].items])
            _, _, current_street_raises = _street_and_aggression(states)
            return float((current_street_raises >= 2).mean())

        self.assertGreater(raise_heavy_fraction(off_policy), raise_heavy_fraction(on_policy))

    def test_opponent_exploration_round_trips_through_training_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            original = HoldemDeepCFRTrainer(seed=3, reservoir_capacity=50,
                                            hidden_size=16, opponent_exploration=0.25)
            original.step(traversals_per_player=2, value_steps=2, batch_size=8)
            original.save_training_state(path, settings={})
            resumed, _ = HoldemDeepCFRTrainer.load_training_state(path)
            self.assertEqual(resumed.opponent_exploration, 0.25)

    def test_baseline_learning_rate_rejects_out_of_range_values(self):
        for invalid in (-0.1, 1.1, 2.0):
            with self.assertRaises(ValueError):
                HoldemDeepCFRTrainer(seed=1, opponent_exploration=0.3,
                                     baseline_learning_rate=invalid)

    def test_baseline_learning_rate_zero_matches_prior_exploration_behavior(self):
        # 0.0 (the default) must take the exact pre-baseline code path: same
        # RNG draws, same advantage samples, no baseline dict ever consulted.
        without_baseline = HoldemDeepCFRTrainer(seed=21, reservoir_capacity=100_000,
                                                 hidden_size=8, opponent_exploration=0.3)
        explicit_zero = HoldemDeepCFRTrainer(seed=21, reservoir_capacity=100_000,
                                             hidden_size=8, opponent_exploration=0.3,
                                             baseline_learning_rate=0.0)
        settings = {"traversals_per_player": 50, "value_steps": 1, "batch_size": 8}
        without_baseline.step(**settings)
        explicit_zero.step(**settings)
        self.assertEqual(explicit_zero._value_baseline, {})
        for seat in (0, 1):
            left, right = without_baseline.advantages[seat].items, explicit_zero.advantages[seat].items
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                np.testing.assert_array_equal(a.targets, b.targets)

    def test_baseline_learning_rate_populates_coarse_keys_with_finite_values(self):
        trainer = HoldemDeepCFRTrainer(seed=23, reservoir_capacity=100_000, hidden_size=8,
                                       opponent_exploration=0.3, baseline_learning_rate=0.1)
        trainer.step(traversals_per_player=80, value_steps=1, batch_size=8)
        self.assertTrue(trainer._value_baseline)
        for (traverser, street, action), value in trainer._value_baseline.items():
            self.assertIn(traverser, (0, 1))
            self.assertIn(street, (0, 1, 2, 3))
            self.assertIn(action, (0, 1, 2, 3, 4))
            self.assertTrue(np.isfinite(value))

    def test_baseline_learning_rate_round_trips_through_training_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            original = HoldemDeepCFRTrainer(seed=23, reservoir_capacity=200, hidden_size=8,
                                            opponent_exploration=0.3, baseline_learning_rate=0.1)
            original.step(traversals_per_player=30, value_steps=1, batch_size=8)
            self.assertTrue(original._value_baseline)
            original.save_training_state(path, settings={})
            resumed, _ = HoldemDeepCFRTrainer.load_training_state(path)
            self.assertEqual(resumed.baseline_learning_rate, 0.1)
            self.assertEqual(resumed._value_baseline, original._value_baseline)

    def test_stratify_advantage_by_street_round_trips_and_defaults_off(self):
        trainer = HoldemDeepCFRTrainer(seed=5)
        self.assertFalse(trainer.stratify_advantage_by_street)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            on = HoldemDeepCFRTrainer(seed=5, reservoir_capacity=50, hidden_size=16,
                                      stratify_advantage_by_street=True)
            # A handful of hands, not 1-2: with very few sampled hands a
            # traverser can end up with zero decisions if the untrained
            # (near-uniform) other seat happens to fold preflop every time.
            on.step(traversals_per_player=10, value_steps=2, batch_size=8)
            on.save_training_state(path, settings={})
            resumed, _ = HoldemDeepCFRTrainer.load_training_state(path)
            self.assertTrue(resumed.stratify_advantage_by_street)

    def test_stratify_advantage_by_street_balances_value_fitting_batches(self):
        # Real Hold'em traversal data is heavily river-skewed (see
        # holdem_coverage); stratified sampling should noticeably flatten
        # the street distribution of the batches actually used to fit the
        # advantage network, without dropping any street entirely.
        trainer = HoldemDeepCFRTrainer(seed=13, reservoir_capacity=100_000, hidden_size=8)
        trainer.step(traversals_per_player=120, value_steps=1, batch_size=8)
        memory = trainer.advantages[1]  # seat 1 sees more postflop decisions
        self.assertGreaterEqual(len(memory), 200)

        def street_counts(stratify):
            key = (lambda sample: holdem_encoding.street_of(sample.state)) if stratify else None
            counts = np.zeros(4, dtype=int)
            for _ in range(20):
                states, _, _, _ = memory.sample(64, with_iterations=True, stratify_key=key)
                for state in states:
                    counts[holdem_encoding.street_of(state)] += 1
            return counts

        unstratified = street_counts(stratify=False)
        stratified = street_counts(stratify=True)
        # Every street must still appear once stratified, and the spread
        # across streets (max/min sample count) must shrink substantially.
        self.assertTrue((stratified > 0).all())
        self.assertLess(stratified.max() - stratified.min(),
                        unstratified.max() - unstratified.min())

    def test_coverage_diagnostic_counts_every_saved_sample_once(self):
        trainer = HoldemDeepCFRTrainer(seed=11, reservoir_capacity=500, hidden_size=8)
        trainer.step(traversals_per_player=20, value_steps=1, batch_size=8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trainer.pt"
            trainer.save_training_state(path, settings={})
            report = analyze(path)
        for seat in (0, 1):
            self.assertEqual(report[f"advantage_seat{seat}"]["samples"],
                             len(trainer.advantages[seat].items))
            by_street = report[f"advantage_seat{seat}"]["by_street"]
            self.assertEqual(sum(by_street.values()),
                             report[f"advantage_seat{seat}"]["samples"])
        self.assertEqual(report["strategy_memory"]["samples"],
                         len(trainer.strategy_memory.items))

    def test_pokerkit_crosscheck_when_installed(self):
        try:
            import pokerkit  # noqa: F401
        except ImportError:
            self.skipTest("Optional pokerkit validation dependency is unavailable")
        from src.evaluation.holdem_pokerkit_crosscheck import crosscheck
        report = crosscheck(hands=10, seed=42)
        self.assertEqual(report["random_hands"], 10)
        self.assertEqual(report["directed_hands"], 16)


if __name__ == "__main__":
    unittest.main()
