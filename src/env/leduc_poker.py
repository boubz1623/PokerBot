"""Two-player fixed-limit Leduc: six cards, two betting rounds, one raise cap."""

from dataclasses import dataclass
from enum import IntEnum
import random


class Action(IntEnum):
    CHECK = 0
    BET = 1
    FOLD = 2
    CALL = 3
    RAISE = 4


class Card(IntEnum):
    JACK_0 = 0
    JACK_1 = 1
    QUEEN_0 = 2
    QUEEN_1 = 3
    KING_0 = 4
    KING_1 = 5

    @property
    def rank(self) -> int:
        return int(self) // 2


@dataclass(frozen=True)
class Observation:
    player: int
    card: Card
    public_card: Card | None
    round: int
    history: tuple[tuple[Action, ...], ...]
    contributions: tuple[int, int]
    pot: int
    legal_actions: tuple[Action, ...]
    terminal: bool


class LeducPoker:
    """Seat 0 opens each round; a bet can be raised once in that round."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._cards: tuple[Card, Card, Card] | None = None
        self.round = 0
        self.history: tuple[tuple[Action, ...], ...] = ((),)
        self.contributions = (1, 1)
        self.current_player: int | None = None
        self.terminal = False
        self.rewards = (0, 0)

    def reset(self, *, seed: int | None = None,
              cards: tuple[Card, Card, Card] | None = None) -> Observation:
        if cards is not None and (len(cards) != 3 or
                                  any(not isinstance(c, Card) for c in cards) or
                                  len(set(cards)) != 3):
            raise ValueError("cards must be three distinct Leduc Card values")
        if seed is not None:
            self._rng.seed(seed)
        self._cards = tuple(self._rng.sample(list(Card), 3)) if cards is None else tuple(cards)
        self.round = 0
        self.history = ((),)
        self.contributions = (1, 1)
        self.current_player = 0
        self.terminal = False
        self.rewards = (0, 0)
        return self.observe(0)

    @property
    def pot(self) -> int:
        return sum(self.contributions)

    @property
    def bet_size(self) -> int:
        return 2 if self.round == 0 else 4

    @property
    def to_call(self) -> int:
        if self.current_player is None:
            return 0
        return max(self.contributions) - self.contributions[self.current_player]

    @property
    def legal_actions(self) -> tuple[Action, ...]:
        if self._cards is None or self.terminal:
            return ()
        if self.to_call == 0:
            return (Action.CHECK, Action.BET)
        if Action.RAISE in self.history[-1]:
            return (Action.FOLD, Action.CALL)
        return (Action.FOLD, Action.CALL, Action.RAISE)

    def observe(self, player: int) -> Observation:
        if self._cards is None:
            raise RuntimeError("Call reset before observing")
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        return Observation(player, self._cards[player],
                           self._cards[2] if self.round == 1 else None,
                           self.round, self.history, self.contributions, self.pot,
                           self.legal_actions if player == self.current_player else (),
                           self.terminal)

    def _finish(self, winner: int | None):
        self.terminal = True
        self.current_player = None
        if winner is None:
            shares = (self.pot / 2, self.pot / 2)
        else:
            shares = (self.pot if winner == 0 else 0,
                      self.pot if winner == 1 else 0)
        self.rewards = tuple(shares[seat] - self.contributions[seat]
                             for seat in (0, 1))

    def _showdown(self):
        assert self._cards is not None
        public = self._cards[2]
        strengths = [(int(self._cards[seat].rank == public.rank), self._cards[seat].rank)
                     for seat in (0, 1)]
        winner = None if strengths[0] == strengths[1] else int(strengths[1] > strengths[0])
        self._finish(winner)

    def _end_round(self):
        if self.round == 0:
            self.round = 1
            self.history += ((),)
            self.current_player = 0
        else:
            self._showdown()

    def step(self, action: Action) -> tuple[float, float]:
        if self._cards is None:
            raise RuntimeError("Call reset before stepping")
        if self.terminal:
            raise RuntimeError("Hand is over; call reset")
        if not isinstance(action, Action) or action not in self.legal_actions:
            raise ValueError(f"Illegal action {action!r}; legal: {self.legal_actions}")
        seat = self.current_player
        assert seat is not None
        history = self.history[-1]
        owed = self.to_call
        if action in (Action.BET, Action.CALL, Action.RAISE):
            amount = (self.bet_size if action == Action.BET else owed +
                      (self.bet_size if action == Action.RAISE else 0))
            chips = list(self.contributions)
            chips[seat] += amount
            self.contributions = tuple(chips)
        self.history = self.history[:-1] + (history + (action,),)
        if action == Action.FOLD:
            self._finish(1 - seat)
        elif action == Action.CALL or (action == Action.CHECK and history == (Action.CHECK,)):
            self._end_round()
        else:
            self.current_player = 1 - seat
        return self.rewards
