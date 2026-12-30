"""Shared Kuhn enumeration constants: every ordered deal and every
decision history per seat. Exact mixed-policy payoffs and best responses
live in src.evaluation.equilibrium_benchmark.
"""

from itertools import permutations

from src.env.kuhn_poker import Action, Card


HISTORIES_BY_SEAT = {
    0: ((), (Action.CHECK, Action.BET)),
    1: ((Action.CHECK,), (Action.BET,)),
}
DEALS = tuple(permutations(Card, 2))
