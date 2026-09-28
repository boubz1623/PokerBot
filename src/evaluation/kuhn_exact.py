"""Exact Kuhn comparisons for deterministic policies.

Every ordered deal is enumerated. A best response is chosen once per private
card and public history, so it cannot peek at the other player's card.
"""

from itertools import product, permutations

from src.env.kuhn_poker import Action, Card, KuhnPoker, LEGAL_ACTIONS


HISTORIES_BY_SEAT = {
    0: ((), (Action.CHECK, Action.BET)),
    1: ((Action.CHECK,), (Action.BET,)),
}
DEALS = tuple(permutations(Card, 2))


def policy_table(agent, seat: int) -> dict[tuple[Card, tuple[Action, ...]], Action]:
    """Query each of a seat's six information sets exactly once."""
    if seat not in (0, 1):
        raise ValueError("seat must be 0 or 1")
    table = {}
    for card in Card:
        other = next(c for c in Card if c != card)
        cards = (card, other) if seat == 0 else (other, card)
        for history in HISTORIES_BY_SEAT[seat]:
            env = KuhnPoker()
            env.reset(cards=cards)
            for action in history:
                env.step(action)
            observation = env.observe(seat)
            action = agent.act(observation)
            if action not in observation.legal_actions:
                raise ValueError(f"Policy chose illegal action {action} at {card}, {history}")
            table[(card, history)] = action
    return table


def exact_payoff(player0: dict, player1: dict) -> float:
    """Expected net chips for seat 0 across all six equally likely deals."""
    total = 0
    for cards in DEALS:
        env = KuhnPoker()
        env.reset(cards=cards)
        while not env.terminal:
            seat = env.current_player
            action = (player0 if seat == 0 else player1)[(cards[seat], env.history)]
            env.step(action)
        total += env.rewards[0]
    return total / len(DEALS)


def exact_match(agent_a, agent_b) -> dict:
    """Agent A's payoff against B, with both seats weighted equally."""
    a0, a1 = policy_table(agent_a, 0), policy_table(agent_a, 1)
    b0, b1 = policy_table(agent_b, 0), policy_table(agent_b, 1)
    by_seat = [exact_payoff(a0, b1), -exact_payoff(b0, a1)]
    return {"by_seat": by_seat, "mean_reward": sum(by_seat) / 2}


def best_response(agent) -> dict:
    """Worst expected reward for a fixed deterministic agent in each seat.

    Kuhn has six information sets per seat, each with two actions. Enumerating
    all 2^6 pure opponent policies finds the best response even if the fixed
    agent later supports a mixed policy (with an appropriate payoff evaluator).
    """
    worst = []
    response_tables = []
    for learner_seat in (0, 1):
        learner = policy_table(agent, learner_seat)
        opponent_seat = 1 - learner_seat
        keys = tuple((card, history) for card in Card
                     for history in HISTORIES_BY_SEAT[opponent_seat])
        choices = tuple(LEGAL_ACTIONS[history] for _, history in keys)
        best_value = float("inf")
        best_table = None
        for actions in product(*choices):
            opponent = dict(zip(keys, actions))
            value = (exact_payoff(learner, opponent) if learner_seat == 0
                     else -exact_payoff(opponent, learner))
            if value < best_value:
                best_value, best_table = value, opponent
        worst.append(best_value)
        response_tables.append({f"{card.name.lower()}:{'-'.join(a.name.lower() for a in history) or 'start'}":
                                action.name.lower() for (card, history), action in best_table.items()})
    return {"worst_case_by_seat": worst, "mean_worst_case": sum(worst) / 2,
            "best_response_actions_by_opponent_seat": response_tables}
