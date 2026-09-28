"""Public-history and own-card encoding for fixed-limit Leduc decisions."""

import numpy as np

from src.env.leduc_poker import Observation


STATE_SIZE = 57  # private 6, public/hidden 7, seat 2, round 2, actions 2*4*5
ACTION_SIZE = 5
ENCODING_VERSION = 1


def encode(observation: Observation) -> np.ndarray:
    if observation.terminal or not observation.legal_actions:
        raise ValueError("Encode only an active decision")
    state = np.zeros(STATE_SIZE, dtype=np.float32)
    state[int(observation.card)] = 1
    state[6 + (int(observation.public_card) + 1
               if observation.public_card is not None else 0)] = 1
    state[13 + observation.player] = 1
    state[15 + observation.round] = 1
    for round_index, history in enumerate(observation.history):
        if len(history) > 4:
            raise ValueError("Leduc betting round exceeds four actions")
        for position, action in enumerate(history):
            state[17 + (round_index * 4 + position) * ACTION_SIZE + int(action)] = 1
    return state


def legal_mask(observation: Observation) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    for action in observation.legal_actions:
        mask[int(action)] = True
    return mask
