"""Information-safe fixed-limit Hold'em decision encoding."""

import numpy as np

from src.env.holdem_poker import DECK, Observation


ACTION_SIZE = 5
MAX_ACTIONS_PER_STREET = 7
ROUND_OFFSET = 208
ROUND_COUNT = 4
STATE_SIZE = 4 * 52 + 4 + 2 + 2 + 4 + 4 * MAX_ACTIONS_PER_STREET * ACTION_SIZE
ENCODING_VERSION = 2
_CARD_INDEX = {card: index for index, card in enumerate(DECK)}


def street_of(state: np.ndarray) -> int:
    """Recover the encoded betting round (0=preflop..3=river) from a state vector."""
    return int(state[ROUND_OFFSET:ROUND_OFFSET + ROUND_COUNT].argmax())


def encode(observation: Observation) -> np.ndarray:
    if observation.terminal or not observation.legal_actions:
        raise ValueError("Encode only an active decision")
    state = np.zeros(STATE_SIZE, dtype=np.float32)
    for card in observation.hole_cards:
        state[_CARD_INDEX[card]] = 1
    for index, card in enumerate(observation.community_cards):
        card_group = 1 if index < 3 else index - 1
        state[52 * card_group + _CARD_INDEX[card]] = 1
    state[ROUND_OFFSET + observation.round] = 1
    state[212 + observation.player] = 1
    state[214 + observation.button] = 1
    state[216:220] = np.asarray((observation.pot, observation.to_call,
                                  *observation.contributions), dtype=np.float32) / 100
    for street, history in enumerate(observation.history):
        if len(history) > MAX_ACTIONS_PER_STREET:
            raise ValueError(f"Hold'em betting street exceeds encoding capacity: "
                             f"round={street}, history={history}")
        for position, action in enumerate(history):
            state[220 + (street * MAX_ACTIONS_PER_STREET + position) * ACTION_SIZE
                  + int(action)] = 1
    return state


def legal_mask(observation: Observation) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    for action in observation.legal_actions:
        mask[int(action)] = True
    return mask
