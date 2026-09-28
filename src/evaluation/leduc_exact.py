"""Full-tree Leduc payoff and information-set best response evaluators."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, field
from itertools import permutations

from src.env.leduc_poker import Action, Card, LeducPoker


DEALS = tuple(permutations(Card, 3))


def distribution(agent, observation) -> dict[Action, float]:
    raw = (agent.action_probabilities(observation) if hasattr(agent, "action_probabilities")
           else {agent.act(observation): 1.0})
    values = {action: float(raw.get(action, 0)) for action in observation.legal_actions}
    if (set(raw) - set(observation.legal_actions) or
            any(value < 0 for value in values.values()) or
            abs(sum(values.values()) - 1) > 1e-6):
        raise ValueError("Invalid Leduc action distribution")
    return values


def expected_payoff(player0, player1) -> float:
    """Seat-0 expected net chips over all ordered private/public card deals."""
    def visit(env):
        if env.terminal:
            return float(env.rewards[0])
        seat = env.current_player
        observation = env.observe(seat)
        policy = player0 if seat == 0 else player1
        total = 0.0
        for action, probability in distribution(policy, observation).items():
            if probability:
                child = copy(env)
                child.step(action)
                total += probability * visit(child)
        return total
    total = 0.0
    for cards in DEALS:
        env = LeducPoker()
        env.reset(cards=cards)
        total += visit(env)
    return total / len(DEALS)


def exact_match(agent, opponent) -> dict:
    by_seat = [expected_payoff(agent, opponent),
               -expected_payoff(opponent, agent)]
    return {"by_seat": by_seat, "mean_reward": sum(by_seat) / 2}


class UniformPolicy:
    def action_probabilities(self, observation):
        probability = 1 / len(observation.legal_actions)
        return {action: probability for action in observation.legal_actions}


def exact_against_random(agent) -> dict:
    return exact_match(agent, UniformPolicy())


@dataclass
class _Node:
    seat: int | None
    key: tuple | None
    reward: float
    probabilities: dict[Action, float] = field(default_factory=dict)
    children: dict[Action, "_Node"] = field(default_factory=dict)
    reach: float = 0.0


def best_response(agent) -> dict:
    """Choose one action per information set, weighted by chance/opponent reach."""
    worst = []
    for agent_seat in (0, 1):
        opponent_seat = 1 - agent_seat
        infosets: dict[tuple, list[_Node]] = defaultdict(list)

        def build(env, reach):
            if env.terminal:
                return _Node(None, None, -float(env.rewards[agent_seat]), reach=reach)
            seat = env.current_player
            observation = env.observe(seat)
            key = ((observation.card, observation.public_card, observation.history)
                   if seat == opponent_seat else None)
            probabilities = ({} if seat == opponent_seat else
                             distribution(agent, observation))
            node = _Node(seat, key, 0.0, probabilities, reach=reach)
            if seat == opponent_seat:
                infosets[key].append(node)
            for action in observation.legal_actions:
                child = copy(env)
                child.step(action)
                child_reach = reach * (probabilities[action] if seat == agent_seat else 1)
                node.children[action] = build(child, child_reach)
            return node

        roots = []
        for cards in DEALS:
            env = LeducPoker()
            env.reset(cards=cards)
            roots.append(build(env, 1 / len(DEALS)))
        chosen: dict[tuple, Action] = {}

        def continuation(node):
            if node.seat is None:
                return node.reward
            if node.seat == opponent_seat:
                return continuation(node.children[chosen[node.key]])
            return sum(probability * continuation(node.children[action])
                       for action, probability in node.probabilities.items() if probability)

        for key in sorted(infosets, key=lambda item: sum(map(len, item[2])), reverse=True):
            nodes = infosets[key]
            actions = tuple(nodes[0].children)
            chosen[key] = max(actions, key=lambda action: sum(
                node.reach * continuation(node.children[action]) for node in nodes))
        response_payoff = sum(continuation(root) for root in roots) / len(roots)
        worst.append(-response_payoff)
    return {"worst_case_by_seat": worst,
            "mean_worst_case": sum(worst) / 2,
            "exploitability": -sum(worst) / 2}
