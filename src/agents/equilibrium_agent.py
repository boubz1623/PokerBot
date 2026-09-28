"""Published two-player Kuhn equilibrium policy, adapted to our action names.

Sources:
https://poker.cs.ualberta.ca/publications/AAAI05.pdf
https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/kuhn_poker/kuhn_poker.cc

The Alberta paper uses gamma for player 0's probability of betting with K;
OpenSpiel calls alpha = gamma / 3 the probability of betting with J.
"""

from fractions import Fraction
import random

from src.env.kuhn_poker import Action, Card, Observation


class EquilibriumAgent:
    """One member of Kuhn's equilibrium family; default gamma = 1/2."""

    def __init__(self, gamma: Fraction = Fraction(1, 2), seed: int = 0):
        self.gamma = Fraction(gamma)
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        self._rng = random.Random(seed)

    def action_probabilities(self, observation: Observation) -> dict[Action, Fraction]:
        if not observation.legal_actions:
            raise ValueError("Expected an active decision observation")
        seat, card, history = observation.player, observation.card, observation.history
        if seat == 0 and history == ():
            aggressive = {Card.JACK: self.gamma / 3,
                          Card.QUEEN: Fraction(0), Card.KING: self.gamma}[card]
        elif seat == 0 and history == (Action.CHECK, Action.BET):
            aggressive = {Card.JACK: Fraction(0),
                          Card.QUEEN: (1 + self.gamma) / 3,
                          Card.KING: Fraction(1)}[card]
        elif seat == 1 and history == (Action.CHECK,):
            aggressive = {Card.JACK: Fraction(1, 3),
                          Card.QUEEN: Fraction(0), Card.KING: Fraction(1)}[card]
        elif seat == 1 and history == (Action.BET,):
            aggressive = {Card.JACK: Fraction(0),
                          Card.QUEEN: Fraction(1, 3),
                          Card.KING: Fraction(1)}[card]
        else:
            raise ValueError("Observation is not a Kuhn decision state")
        passive, active = observation.legal_actions
        return {passive: 1 - aggressive, active: aggressive}

    def act(self, observation: Observation) -> Action:
        distribution = self.action_probabilities(observation)
        passive, active = observation.legal_actions
        return active if self._rng.random() < float(distribution[active]) else passive
