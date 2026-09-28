"""Advance from one learner decision to its next decision or terminal payoff."""

import numpy as np

from src.env.kuhn_poker import Action, KuhnPoker
from src.rl.encoding import ACTION_SIZE, STATE_SIZE, encode, legal_mask
from src.rl.replay_buffer import Transition


def advance_opponent(env: KuhnPoker, learner_seat: int, opponent):
    if learner_seat not in (0, 1):
        raise ValueError("learner_seat must be 0 or 1")
    while not env.terminal and env.current_player != learner_seat:
        env.step(opponent.act(env.observe(env.current_player)))


def learner_step(env: KuhnPoker, learner_seat: int, action: Action, opponent) -> Transition:
    if env.terminal or env.current_player != learner_seat:
        raise ValueError("Transition must begin at the learner's decision")
    state = encode(env.observe(learner_seat))
    env.step(action)
    advance_opponent(env, learner_seat, opponent)
    if env.terminal:
        return Transition(state, int(action), float(env.rewards[learner_seat]),
                          np.zeros(STATE_SIZE, dtype=np.float32), True,
                          np.zeros(ACTION_SIZE, dtype=np.bool_))
    observation = env.observe(learner_seat)
    return Transition(state, int(action), 0.0, encode(observation), False,
                      legal_mask(observation))
