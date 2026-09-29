"""Two-player fixed-limit Texas Hold'em with net-chip rewards.

Blinds are 1/2 chips. Bets and raises are 2 chips preflop/on the flop and
4 chips on the turn/river. The raise caps follow Appendix A of the Deep CFR
paper: three raises in the first two rounds, four in the last two rounds.
"""

from collections import Counter
from dataclasses import dataclass
from enum import Enum, IntEnum
from itertools import combinations
import random
from typing import Sequence


class Action(IntEnum):
    CHECK = 0
    BET = 1
    FOLD = 2
    CALL = 3
    RAISE = 4


class Suit(Enum):
    CLUBS = "c"
    DIAMONDS = "d"
    HEARTS = "h"
    SPADES = "s"


@dataclass(frozen=True)
class Card:
    rank: int  # 2 through 14, with Ace high
    suit: Suit

    def __post_init__(self):
        if type(self.rank) is not int or not 2 <= self.rank <= 14 or not isinstance(self.suit, Suit):
            raise ValueError("A card needs a rank from 2 to 14 and a Suit")

    def __str__(self) -> str:
        return "23456789TJQKA"[self.rank - 2] + self.suit.value


DECK = tuple(Card(rank, suit) for suit in Suit for rank in range(2, 15))


def evaluate_five(cards: Sequence[Card]) -> tuple[int, ...]:
    """Rank five cards; larger tuples win, with category then kickers."""
    if len(cards) != 5 or len(set(cards)) != 5:
        raise ValueError("Exactly five distinct cards are required")
    ranks = sorted((card.rank for card in cards), reverse=True)
    counts = Counter(ranks)
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    flush = len({card.suit for card in cards}) == 1
    distinct = set(ranks)
    straight_high = (5 if distinct == {14, 5, 4, 3, 2} else
                     max(distinct) if len(distinct) == 5 and max(distinct) - min(distinct) == 4 else 0)
    if flush and straight_high:
        return (8, straight_high)
    if groups[0][0] == 4:
        return (7, groups[0][1], groups[1][1])
    if [count for count, _ in groups] == [3, 2]:
        return (6, groups[0][1], groups[1][1])
    if flush:
        return (5, *ranks)
    if straight_high:
        return (4, straight_high)
    if groups[0][0] == 3:
        return (3, groups[0][1], *sorted((rank for rank in ranks if rank != groups[0][1]), reverse=True))
    if groups[0][0] == 2 and groups[1][0] == 2:
        pairs = sorted((groups[0][1], groups[1][1]), reverse=True)
        return (2, *pairs, groups[2][1])
    if groups[0][0] == 2:
        return (1, groups[0][1], *sorted((rank for rank in ranks if rank != groups[0][1]), reverse=True))
    return (0, *ranks)


def best_hand(cards: Sequence[Card]) -> tuple[int, ...]:
    """Best five-card hand from five to seven distinct cards."""
    if not 5 <= len(cards) <= 7 or len(set(cards)) != len(cards):
        raise ValueError("A hand needs five to seven distinct cards")
    return max(evaluate_five(hand) for hand in combinations(cards, 5))


@dataclass(frozen=True)
class Observation:
    player: int
    hole_cards: tuple[Card, Card]
    community_cards: tuple[Card, ...]
    round: int  # 0 preflop, 1 flop, 2 turn, 3 river
    button: int
    history: tuple[tuple[Action, ...], ...]
    contributions: tuple[int, int]
    pot: int
    to_call: int
    legal_actions: tuple[Action, ...]
    terminal: bool


class HoldemPoker:
    """Heads-up fixed-limit Hold'em. Call reset before each hand.

    Optional test cards are ordered: player 0's two hole cards, player 1's
    two hole cards, then the five community cards. Normal deals are random.
    """

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._cards: tuple[Card, ...] | None = None
        self._hands_dealt = 0
        self.button = 0
        self.round = 0
        self.history: tuple[tuple[Action, ...], ...] = ((),)
        self.contributions = (0, 0)
        self._street_contributions = (0, 0)
        self.raises_this_round = 0
        self.current_player: int | None = None
        self.terminal = False
        self.rewards = (0.0, 0.0)

    def reset(self, *, seed: int | None = None, button: int | None = None,
              cards: tuple[Card, ...] | None = None) -> Observation:
        if button is not None and (type(button) is not int or button not in (0, 1)):
            raise ValueError("button must be 0 or 1")
        if cards is not None and (len(cards) != 9 or
                                  any(not isinstance(card, Card) for card in cards) or
                                  len(set(cards)) != 9):
            raise ValueError("cards must contain nine distinct Card values")
        if seed is not None:
            self._rng.seed(seed)
        self._cards = tuple(self._rng.sample(DECK, 9)) if cards is None else tuple(cards)
        self.button = self._hands_dealt % 2 if button is None else button
        self._hands_dealt += 1
        self.round = 0
        self.history = ((),)
        blinds = [0, 0]
        blinds[self.button] = 1
        blinds[1 - self.button] = 2
        self.contributions = tuple(blinds)
        self._street_contributions = tuple(blinds)
        self.raises_this_round = 0
        self.current_player = self.button
        self.terminal = False
        self.rewards = (0.0, 0.0)
        return self.observe(self.current_player)

    @property
    def pot(self) -> int:
        return sum(self.contributions)

    @property
    def bet_size(self) -> int:
        return 2 if self.round < 2 else 4

    @property
    def raise_cap(self) -> int:
        return 3 if self.round < 2 else 4

    @property
    def community_cards(self) -> tuple[Card, ...]:
        if self._cards is None:
            return ()
        revealed = (0, 3, 4, 5)[self.round]
        return self._cards[4:4 + revealed]

    @property
    def to_call(self) -> int:
        if self.current_player is None:
            return 0
        return max(self._street_contributions) - self._street_contributions[self.current_player]

    @property
    def legal_actions(self) -> tuple[Action, ...]:
        if self._cards is None or self.terminal:
            return ()
        # After the small blind calls, the big blind retains its option to
        # check or raise, even though no chips remain to be called.
        if self.round == 0 and self.history[-1] == (Action.CALL,) and self.current_player == 1 - self.button:
            return (Action.CHECK, Action.RAISE)
        if self.to_call == 0:
            return (Action.CHECK, Action.BET)
        if self.raises_this_round >= self.raise_cap:
            return (Action.FOLD, Action.CALL)
        return (Action.FOLD, Action.CALL, Action.RAISE)

    def observe(self, player: int) -> Observation:
        if self._cards is None:
            raise RuntimeError("Call reset before observing")
        if type(player) is not int or player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        hole = self._cards[2 * player:2 * player + 2]
        owed = max(self._street_contributions) - self._street_contributions[player]
        return Observation(player, hole, self.community_cards, self.round,
                           self.button, self.history, self.contributions, self.pot,
                           owed, self.legal_actions if player == self.current_player else (),
                           self.terminal)

    def _finish(self, winner: int | None) -> None:
        self.terminal = True
        self.current_player = None
        if winner is None:
            shares = (self.pot / 2, self.pot / 2)
        else:
            shares = (self.pot if winner == 0 else 0, self.pot if winner == 1 else 0)
        self.rewards = tuple(shares[player] - self.contributions[player] for player in (0, 1))

    def _advance_round(self) -> None:
        if self.round == 3:
            assert self._cards is not None
            board = self._cards[4:9]
            strengths = [best_hand((*self._cards[2 * player:2 * player + 2], *board))
                         for player in (0, 1)]
            winner = None if strengths[0] == strengths[1] else int(strengths[1] > strengths[0])
            self._finish(winner)
            return
        self.round += 1
        self.history += ((),)
        self._street_contributions = (0, 0)
        self.raises_this_round = 0
        self.current_player = 1 - self.button

    def step(self, action: Action) -> tuple[float, float]:
        if self._cards is None:
            raise RuntimeError("Call reset before stepping")
        if self.terminal:
            raise RuntimeError("Hand is over; call reset")
        if not isinstance(action, Action) or action not in self.legal_actions:
            raise ValueError(f"Illegal action {action!r}; legal: {self.legal_actions}")
        player = self.current_player
        assert player is not None
        old_history = self.history[-1]
        owed = self.to_call
        if action in (Action.BET, Action.CALL, Action.RAISE):
            amount = owed if action == Action.CALL else owed + self.bet_size
            total = list(self.contributions)
            street = list(self._street_contributions)
            total[player] += amount
            street[player] += amount
            self.contributions = tuple(total)
            self._street_contributions = tuple(street)
        if action == Action.RAISE:
            self.raises_this_round += 1
        self.history = self.history[:-1] + (old_history + (action,),)
        if action == Action.FOLD:
            self._finish(1 - player)
        elif action == Action.CALL:
            if self.round == 0 and old_history == () and player == self.button:
                self.current_player = 1 - player  # big blind's option
            else:
                self._advance_round()
        elif action == Action.CHECK and (
            old_history == (Action.CHECK,) or
            (self.round == 0 and old_history == (Action.CALL,) and player == 1 - self.button)
        ):
            self._advance_round()
        else:
            self.current_player = 1 - player
        return self.rewards
