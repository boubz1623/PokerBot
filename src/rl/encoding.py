"""Nine inputs: own card (3), seat (2), public decision history (4)."""

import numpy as np

from src.env.kuhn_poker import Action, Observation

HISTORIES = ((), (Action.CHECK,), (Action.BET,), (Action.CHECK, Action.BET))
STATE_SIZE = 9
ACTION_SIZE = 4
ENCODING_VERSION = 1


def encode(observation: Observation) -> np.ndarray:
    if observation.terminal or not observation.legal_actions:
        raise ValueError("Encode only an acting player's decision observation")
    state = np.zeros(STATE_SIZE, dtype=np.float32)
    state[int(observation.card)] = 1
    state[3 + observation.player] = 1
    state[5 + HISTORIES.index(observation.history)] = 1
    return state


def legal_mask(observation: Observation) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    for action in observation.legal_actions:
        mask[int(action)] = True
    return mask
