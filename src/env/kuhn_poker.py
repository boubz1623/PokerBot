"""Two-player Kuhn Poker. Rewards are net chips, including the ante."""

from dataclasses import dataclass
from enum import IntEnum
import random


class Action(IntEnum):
    CHECK = 0
    BET = 1
    FOLD = 2
    CALL = 3


class Card(IntEnum):
    JACK = 0
    QUEEN = 1
    KING = 2


# Each entry is a public decision history and its legal next actions.
LEGAL_ACTIONS = {
    (): (Action.CHECK, Action.BET),
    (Action.CHECK,): (Action.CHECK, Action.BET),
    (Action.BET,): (Action.FOLD, Action.CALL),
    (Action.CHECK, Action.BET): (Action.FOLD, Action.CALL),
}


@dataclass(frozen=True)
class Observation:
    """An information set: no opponent card or deck is exposed."""

    player: int
    card: Card
    history: tuple[Action, ...]
    contributions: tuple[int, int]
    pot: int
    legal_actions: tuple[Action, ...]
    terminal: bool


class KuhnPoker:
    """Player 0 acts first. Call reset before each hand, then step actions.

    step returns the final two-player reward tuple, or (0, 0) mid-hand.
    Observation is requested separately for the next acting player.
    """

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._cards: tuple[Card, Card] | None = None
        self.history: tuple[Action, ...] = ()
        self.contributions = (1, 1)
        self.current_player: int | None = None
        self.terminal = False
        self.rewards = (0, 0)

    def reset(self, *, seed: int | None = None,
              cards: tuple[Card, Card] | None = None) -> Observation:
        """Deal a fresh hand. Explicit cards are for tests, never agent input.

        Omitting seed advances the existing RNG; supplying it restarts it.
        """
        if cards is not None:
            if len(cards) != 2 or any(not isinstance(c, Card) for c in cards):
                raise ValueError("cards must contain exactly two Card values")
            if cards[0] == cards[1]:
                raise ValueError("Players must receive distinct cards")
        if seed is not None:
            self._rng.seed(seed)
        self._cards = tuple(self._rng.sample(list(Card), 2)) if cards is None else tuple(cards)
        self.history = ()
        self.contributions = (1, 1)
        self.current_player = 0
        self.terminal = False
        self.rewards = (0, 0)
        return self.observe(0)

    @property
    def pot(self) -> int:
        return sum(self.contributions)

    @property
    def legal_actions(self) -> tuple[Action, ...]:
        if self._cards is None or self.terminal:
            return ()
        return LEGAL_ACTIONS[self.history]

    def observe(self, player: int) -> Observation:
        if self._cards is None:
            raise RuntimeError("Call reset before observing")
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        return Observation(player, self._cards[player], self.history,
                           self.contributions, self.pot,
                           self.legal_actions if player == self.current_player else (),
                           self.terminal)

    def step(self, action: Action) -> tuple[int, int]:
        if self._cards is None:
            raise RuntimeError("Call reset before stepping")
        if self.terminal:
            raise RuntimeError("Hand is over; call reset")
        if not isinstance(action, Action) or action not in self.legal_actions:
            raise ValueError(f"Illegal action {action!r}; legal: {self.legal_actions}")
        player = self.current_player
        assert player is not None
        if action in (Action.BET, Action.CALL):
            chips = list(self.contributions)
            chips[player] += 1
            self.contributions = tuple(chips)
        self.history += (action,)
        if self.history in LEGAL_ACTIONS:
            self.current_player = 1 - player
            return self.rewards

        self.terminal = True
        self.current_player = None
        if action == Action.FOLD:
            winner = 1 - player
        else:
            winner = 0 if self._cards[0] > self._cards[1] else 1
        # Return the pot to the winner, then subtract each player's investment.
        self.rewards = tuple((self.pot if p == winner else 0) - self.contributions[p]
                             for p in (0, 1))
        return self.rewards
