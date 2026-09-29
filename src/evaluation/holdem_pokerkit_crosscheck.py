"""Replay Hold'em hands in independent PokerKit 0.7.6 and compare rules.

Install the optional validation dependency with `pip install pokerkit==0.7.6`.
PokerKit's per-street bet/raise counts are set to (3, 4, 5, 5) to match this
project's three preflop raises, three flop raises, and four late raises.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random

from src.env.holdem_poker import Action, DECK, HoldemPoker, best_hand


def _pokerkit():
    try:
        from pokerkit import Automation, FixedLimitTexasHoldem, StandardHighHand
    except ImportError as exc:
        raise RuntimeError("Install optional dependency: pip install pokerkit==0.7.6") from exc
    return Automation, FixedLimitTexasHoldem, StandardHighHand


def _make_reference(cards, button):
    Automation, FixedLimitTexasHoldem, _ = _pokerkit()
    automations = (Automation.ANTE_POSTING, Automation.BET_COLLECTION,
                   Automation.BLIND_OR_STRADDLE_POSTING,
                   Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
                   Automation.HAND_KILLING, Automation.CHIPS_PUSHING,
                   Automation.CHIPS_PULLING)
    state = FixedLimitTexasHoldem.create_state(
        automations, True, 0, (1, 2), 2, 4, 1000, 2)
    caps = (3, 4, 5, 5)
    state.streets = tuple(replace(street,
                                  max_completion_betting_or_raising_count=caps[index])
                          for index, street in enumerate(state.streets))
    pk_to_ours = (1 - button, button)  # PokerKit seat 0 is big blind.
    for ours in pk_to_ours:
        state.deal_hole("".join(map(str, cards[2 * ours:2 * ours + 2])))
    unused = [card for card in DECK if card not in cards]
    return state, pk_to_ours, unused[:3]


def _reference_actions(state, env):
    if state.actor_index is None:
        raise AssertionError("PokerKit has no actor at a live decision")
    owed = max(state.bets) - state.bets[state.actor_index]
    actions = []
    if state.can_fold():
        actions.append(Action.FOLD)
    if state.can_check_or_call():
        actions.append(Action.CALL if owed else Action.CHECK)
    if state.can_complete_bet_or_raise_to():
        actions.append(Action.RAISE if owed or
                       (env.round == 0 and env.history[-1] == (Action.CALL,))
                       else Action.BET)
    return set(actions)


def _check_state(env, state, pk_to_ours):
    if env.terminal:
        if state.status:
            raise AssertionError("PokerKit did not terminate")
        for pk_seat, ours in enumerate(pk_to_ours):
            if state.stacks[pk_seat] - 1000 != env.rewards[ours]:
                raise AssertionError("Terminal payout mismatch")
        return
    if state.actor_index is None or pk_to_ours[state.actor_index] != env.current_player:
        raise AssertionError("Acting player mismatch")
    for pk_seat, ours in enumerate(pk_to_ours):
        if 1000 - state.stacks[pk_seat] != env.contributions[ours]:
            raise AssertionError("Contribution mismatch")
    if _reference_actions(state, env) != set(env.legal_actions):
        raise AssertionError(f"Legal action mismatch at round={env.round} "
                             f"history={env.history}: {_reference_actions(state, env)} "
                             f"versus {set(env.legal_actions)}; "
                             f"reference count={state.completion_betting_or_raising_count}")


def replay(cards, button, actions):
    env = HoldemPoker()
    env.reset(cards=cards, button=button)
    state, pk_to_ours, burns = _make_reference(cards, button)
    _check_state(env, state, pk_to_ours)
    for action in actions:
        if env.terminal:
            raise ValueError("Action script continues after terminal state")
        old_round = env.round
        if action == Action.FOLD:
            state.fold()
        elif action in (Action.CHECK, Action.CALL):
            state.check_or_call()
        else:
            state.complete_bet_or_raise_to()
        env.step(action)
        if not env.terminal and env.round != old_round:
            if not state.can_burn_card():
                raise AssertionError("PokerKit did not advance to next street")
            state.burn_card(str(burns[old_round]))
            start, count = ((4, 3), (7, 1), (8, 1))[old_round]
            state.deal_board("".join(map(str, cards[start:start + count])))
        _check_state(env, state, pk_to_ours)
    if not env.terminal:
        raise ValueError("Action script did not finish hand")
    return env.rewards


def crosscheck(*, hands: int = 100, seed: int = 42) -> dict:
    if hands < 1:
        raise ValueError("hands must be positive")
    _, _, StandardHighHand = _pokerkit()
    rng = random.Random(seed)
    directed = (
        (Action.FOLD,),
        (Action.CALL, Action.CHECK,
         Action.CHECK, Action.CHECK, Action.CHECK, Action.CHECK,
         Action.CHECK, Action.CHECK),
        (Action.RAISE, Action.RAISE, Action.RAISE, Action.CALL,
         Action.CHECK, Action.CHECK, Action.CHECK, Action.CHECK,
         Action.CHECK, Action.CHECK),
        (Action.CALL, Action.CHECK,
         Action.BET, Action.RAISE, Action.RAISE, Action.RAISE, Action.CALL,
         Action.CHECK, Action.CHECK, Action.CHECK, Action.CHECK),
        (Action.CALL, Action.CHECK, Action.CHECK, Action.CHECK,
         Action.BET, Action.RAISE, Action.RAISE, Action.RAISE, Action.RAISE,
         Action.CALL, Action.CHECK, Action.CHECK),
        (Action.CALL, Action.CHECK, Action.CHECK, Action.CHECK,
         Action.CHECK, Action.CHECK, Action.BET, Action.RAISE,
         Action.RAISE, Action.RAISE, Action.RAISE, Action.CALL),
    )
    for button in (0, 1):
        for actions in directed:
            replay(tuple(rng.sample(DECK, 9)), button, actions)
    card_by_name = {str(card): card for card in DECK}
    for spec in ("Ts 2c 9c 8c Ah Kd Qh Jc 3s",
                 "2c 3d 4c 5d Ah Kh Qh Jh Th"):
        cards = tuple(card_by_name[name] for name in spec.split())
        for button in (0, 1):
            replay(cards, button, directed[1])
    checked = 0
    for index in range(hands):
        cards = tuple(rng.sample(DECK, 9))
        button = index % 2
        env = HoldemPoker()
        env.reset(cards=cards, button=button)
        actions = []
        while not env.terminal:
            action = rng.choice(env.legal_actions)
            actions.append(action)
            env.step(action)
        replay(cards, button, actions)
        checked += 1
        for seat in (0, 1):
            ours = best_hand((*cards[2 * seat:2 * seat + 2], *cards[4:]))
            other = StandardHighHand.from_game(
                "".join(map(str, cards[2 * seat:2 * seat + 2])),
                "".join(map(str, cards[4:])))
            for opponent in (1 - seat,):
                ours_opponent = best_hand((*cards[2 * opponent:2 * opponent + 2], *cards[4:]))
                other_opponent = StandardHighHand.from_game(
                    "".join(map(str, cards[2 * opponent:2 * opponent + 2])),
                    "".join(map(str, cards[4:])))
                if (ours > ours_opponent) != (other > other_opponent) or (
                    ours == ours_opponent) != (other == other_opponent):
                    raise AssertionError("Seven-card hand ranking mismatch")
    return {"random_hands": checked, "directed_hands": 2 * len(directed) + 4,
            "seat_swaps": True,
            "checked": ["actors", "legal_actions", "contributions",
                        "terminal_payouts", "showdown_hand_order"],
            "reference": "PokerKit 0.7.6 FixedLimitTexasHoldem"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(crosscheck(hands=args.hands, seed=args.seed), indent=2) + "\n"
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
