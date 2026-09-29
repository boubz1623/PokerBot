"""Paired-deal, seat-swapped benchmarks for a Hold'em policy."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean, stdev

from src.agents.neural_policy import NeuralPolicy
from src.agents.sd_cfr_policy import SDCFRPolicy
from src.env.holdem_poker import Action, DECK, HoldemPoker, best_hand


def _showdown_equity_baseline(cards: tuple, candidate_seat: int) -> int:
    """Cheap, deterministic control-variate baseline for evaluation variance
    reduction ("AIVAT-lite"): +1/-1/0 for whether the candidate's cards would
    win/lose/tie a hand that went straight to showdown with no betting at
    all, using the same nine already-known cards. Needs no simulation, so
    it is fast; it is also only weakly informative (it ignores betting
    entirely), so it only partially captures AIVAT's full baseline-corrected
    approach.

    Any deterministic baseline keeps the corrected estimator's mean exactly
    equal to the uncorrected mean (see _apply_control_variate); a baseline
    correlated with the actual outcome just reduces variance more than an
    uninformative one would. This mirrors the training-side VR-MCCFR
    baseline in src.training.train_deep_cfr -- same "any baseline is
    unbiased, a better one helps more" principle, applied to evaluation
    instead of training.
    """
    player0_hand = best_hand((cards[0], cards[1], *cards[4:9]))
    player1_hand = best_hand((cards[2], cards[3], *cards[4:9]))
    if player0_hand == player1_hand:
        result = 0
    else:
        result = 1 if player0_hand > player1_hand else -1
    return result if candidate_seat == 0 else -result


def _apply_control_variate(values: list, controls: list) -> list:
    """Subtract each sample's (baseline - mean baseline) from its value.
    Unbiased for any baseline: sum(baseline_i - mean(baseline)) is exactly
    zero, so mean(corrected) == mean(values) exactly, regardless of how
    informative the baseline is -- only the variance changes."""
    control_mean = mean(controls)
    return [value - (control - control_mean) for value, control in zip(values, controls)]


class FixedAgent:
    def __init__(self, style: str, seed: int = 0):
        if style not in ("random", "call_check", "aggressive", "hand_aware"):
            raise ValueError("Unknown baseline")
        self.style = style
        self.rng = random.Random(seed)

    def act(self, observation):
        legal = observation.legal_actions
        if self.style == "random":
            return self.rng.choice(legal)
        if self.style == "hand_aware":
            hole = observation.hole_cards
            if observation.round == 0:
                ranks = sorted((card.rank for card in hole), reverse=True)
                suited = hole[0].suit == hole[1].suit
                strong = ranks[0] == ranks[1] or (ranks[0] == 14 and ranks[1] >= 10)
                playable = strong or ranks[0] >= 12 or (
                    suited and ranks[0] - ranks[1] <= 2)
            else:
                category = best_hand((*hole, *observation.community_cards))[0]
                strong, playable = category >= 2, category >= 1
            if strong:
                for action in (Action.RAISE, Action.BET):
                    if action in legal:
                        return action
            if playable or observation.to_call == 0:
                for action in (Action.CHECK, Action.CALL):
                    if action in legal:
                        return action
            return Action.FOLD
        if self.style == "aggressive":
            for action in (Action.RAISE, Action.BET, Action.CALL, Action.CHECK):
                if action in legal:
                    return action
        for action in (Action.CHECK, Action.CALL):
            if action in legal:
                return action
        raise RuntimeError("No passive action available")


def _play(cards, candidate_seat, button, policy, baseline):
    env = HoldemPoker()
    env.reset(cards=cards, button=button)
    if hasattr(policy, "start_hand"):
        policy.start_hand(candidate_seat)
    if hasattr(baseline, "start_hand"):
        baseline.start_hand(1 - candidate_seat)
    counts = Counter()
    decisions = 0
    while not env.terminal:
        seat = env.current_player
        observation = env.observe(seat)
        action = policy.act(observation) if seat == candidate_seat else baseline.act(observation)
        if action not in observation.legal_actions:
            raise ValueError(f"Policy returned illegal action {action}")
        counts[("candidate" if seat == candidate_seat else "baseline", action.name.lower())] += 1
        env.step(action)
        decisions += 1
        if decisions > 30:
            raise RuntimeError("Hold'em hand did not terminate")
    if sum(env.rewards) != 0:
        raise RuntimeError("Non-zero-sum hand")
    return env.rewards[candidate_seat], counts


def load_policy(path: Path, *, seed: int = 0):
    path = Path(path)
    if path.suffix == ".json":
        return SDCFRPolicy.load(path, seed=seed)
    policy = NeuralPolicy.load(path, seed=seed)
    if policy.config.game != "holdem":
        raise ValueError(f"Checkpoint is not Hold'em: {path}")
    return policy


def benchmark(policy, *, pairs: int = 1000, seed: int = 42,
              baselines: tuple[str, ...] = ("random", "call_check", "aggressive",
                                           "hand_aware"),
              opponent_checkpoints: tuple[Path, ...] = (),
              use_control_variate: bool = False) -> dict:
    if pairs < 1 or (not baselines and not opponent_checkpoints):
        raise ValueError("Need pairs and baselines")
    rng = random.Random(seed)
    deals = [tuple(rng.sample(DECK, 9)) for _ in range(pairs)]
    opponents = [(name, FixedAgent(name, seed + 100 + index))
                 for index, name in enumerate(baselines)]
    for index, path in enumerate(opponent_checkpoints):
        path = Path(path)
        agent = load_policy(path, seed=seed + 1000 + index)
        opponents.append((f"checkpoint:{path.parent.name}/{path.name}", agent))
    if len({name for name, _ in opponents}) != len(opponents):
        raise ValueError("Opponent names must be unique")
    results = {}
    for baseline_name, baseline in opponents:
        pair_means = []
        pair_controls = []
        seat_rewards = [[], []]
        action_counts = Counter()
        for cards in deals:
            # Swap only the hole-card seats. Candidate, opponent, and board
            # cards are identical in the two games; relative button changes.
            swapped = (*cards[2:4], *cards[:2], *cards[4:])
            first, counts = _play(cards, 0, 0, policy, baseline)
            action_counts.update(counts)
            second, counts = _play(swapped, 1, 0, policy, baseline)
            action_counts.update(counts)
            seat_rewards[0].append(first)
            seat_rewards[1].append(second)
            pair_means.append((first + second) / 2)
            if use_control_variate:
                pair_controls.append((_showdown_equity_baseline(cards, 0) +
                                      _showdown_equity_baseline(swapped, 1)) / 2)
        raw_stderr = stdev(pair_means) / pairs ** 0.5 if pairs > 1 else None
        values = _apply_control_variate(pair_means, pair_controls) if use_control_variate else pair_means
        average = mean(values)
        stderr = stdev(values) / pairs ** 0.5 if pairs > 1 else None
        results[baseline_name] = {
            "hands": 2 * pairs,
            "net_chips_per_hand": average,
            "approx_95_percent_ci": ([average - 1.96 * stderr,
                                       average + 1.96 * stderr] if stderr is not None else None),
            "by_candidate_seat": [mean(rewards) for rewards in seat_rewards],
            "actions": {role: {action: action_counts[(role, action)]
                               for action in ("check", "bet", "fold", "call", "raise")}
                        for role in ("candidate", "baseline")},
            **({"control_variate": {"raw_approx_95_percent_ci":
                                    ([average - 1.96 * raw_stderr,
                                      average + 1.96 * raw_stderr] if raw_stderr is not None else None)}}
               if use_control_variate else {}),
        }
    return {"pairs": pairs, "seed": seed,
            "method": "same private cards and board, candidate swaps seat and button role",
            "use_control_variate": use_control_variate,
            "results": results}


def paired_compare(candidate_checkpoint: Path, reference_checkpoint: Path, *,
                   pairs: int = 1000, seed: int = 42,
                   baselines: tuple[str, ...] = ("random", "call_check",
                                                    "aggressive", "hand_aware"),
                   opponent_checkpoints: tuple[Path, ...] = ()) -> dict:
    """Compare two policies on identical deal pairs, reporting paired deltas."""
    if pairs < 2 or (not baselines and not opponent_checkpoints):
        raise ValueError("Need at least two pairs and one opponent")
    rng = random.Random(seed)
    deals = [tuple(rng.sample(DECK, 9)) for _ in range(pairs)]
    opponents = [(name, None) for name in baselines]
    opponents += [(f"checkpoint:{Path(path).parent.name}/{Path(path).name}", Path(path))
                  for path in opponent_checkpoints]
    if len({name for name, _ in opponents}) != len(opponents):
        raise ValueError("Opponent names must be unique")
    results = {}
    for index, (name, path) in enumerate(opponents):
        candidate = load_policy(candidate_checkpoint, seed=seed + 1)
        reference = load_policy(reference_checkpoint, seed=seed + 1)
        if path is None:
            candidate_opponent = FixedAgent(name, seed + 100 + index)
            reference_opponent = FixedAgent(name, seed + 100 + index)
        else:
            candidate_opponent = load_policy(path, seed=seed + 1000 + index)
            reference_opponent = load_policy(path, seed=seed + 1000 + index)
        candidate_values, reference_values, differences = [], [], []
        for cards in deals:
            swapped = (*cards[2:4], *cards[:2], *cards[4:])
            candidate_value = (_play(cards, 0, 0, candidate, candidate_opponent)[0] +
                               _play(swapped, 1, 0, candidate, candidate_opponent)[0]) / 2
            reference_value = (_play(cards, 0, 0, reference, reference_opponent)[0] +
                               _play(swapped, 1, 0, reference, reference_opponent)[0]) / 2
            candidate_values.append(candidate_value)
            reference_values.append(reference_value)
            differences.append(candidate_value - reference_value)
        average_difference = mean(differences)
        margin = 1.96 * stdev(differences) / pairs ** 0.5
        results[name] = {
            "candidate_net_chips_per_hand": mean(candidate_values),
            "reference_net_chips_per_hand": mean(reference_values),
            "difference_net_chips_per_hand": average_difference,
            "difference_approx_95_percent_ci": [average_difference - margin,
                                                 average_difference + margin],
        }
    return {"candidate": str(candidate_checkpoint),
            "reference": str(reference_checkpoint),
            "pairs": pairs, "seed": seed,
            "method": "same deal pairs and independent identically seeded opponent copies; "
                      "normal-approximation CI over paired deal differences",
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--candidate-baseline", choices=("random", "call_check",
                                                         "aggressive", "hand_aware"))
    parser.add_argument("--opponent-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--reference-checkpoint", type=Path)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--control-variate", action="store_true",
                        help="Apply the deterministic showdown-equity control-variate "
                             "correction (AIVAT-lite) to reduce net_chips_per_hand's "
                             "variance. Only applies to the single-policy benchmark, "
                             "not --reference-checkpoint comparisons: a paired "
                             "candidate-minus-reference difference already cancels this "
                             "baseline exactly, since it depends only on the cards.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) == (args.candidate_baseline is None):
        parser.error("provide exactly one checkpoint or --candidate-baseline")
    if args.reference_checkpoint and not args.checkpoint:
        parser.error("paired comparison requires a candidate checkpoint")
    if args.reference_checkpoint:
        report = paired_compare(args.checkpoint, args.reference_checkpoint,
                                pairs=args.pairs, seed=args.seed,
                                opponent_checkpoints=tuple(args.opponent_checkpoint))
    elif args.candidate_baseline:
        policy = FixedAgent(args.candidate_baseline, seed=args.seed + 1)
    else:
        policy = load_policy(args.checkpoint, seed=args.seed + 1)
    if not args.reference_checkpoint:
        report = benchmark(policy, pairs=args.pairs, seed=args.seed,
                           opponent_checkpoints=tuple(args.opponent_checkpoint),
                           use_control_variate=args.control_variate)
        report["candidate"] = args.candidate_baseline or str(args.checkpoint)
    payload = json.dumps(report, indent=2) + "\n"
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
