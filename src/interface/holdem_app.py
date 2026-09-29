"""Local browser game against a saved PyTorch (or SD-CFR) Hold'em policy."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import secrets
from threading import RLock

from flask import Flask, jsonify, render_template, request, session

from src.env.holdem_poker import Action, Card, HoldemPoker, best_hand
from src.evaluation.holdem_benchmark import load_policy


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/holdem_deep_cfr_seed42/average_policy.pt"

_CATEGORY_NAMES = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight",
                   "Flush", "Full House", "Four of a Kind", "Straight Flush")
_STREET_NAMES = ("Preflop", "Flop", "Turn", "River")


def _card_view(card: Card) -> dict:
    return {"rank": "23456789TJQKA"[card.rank - 2], "suit": card.suit.value}


def _category_name(cards: tuple) -> str:
    category, *kickers = best_hand(cards)
    if category == 8 and kickers[0] == 14:
        return "Royal Flush"
    return _CATEGORY_NAMES[category]


@dataclass
class GameState:
    env: HoldemPoker
    human_seat: int = 0
    hand_number: int = 1
    hands_completed: int = 0
    net_chips: float = 0
    events: list[dict] = field(default_factory=list)
    settled: bool = False

    def settle(self) -> None:
        if self.env.terminal and not self.settled:
            self.net_chips += self.env.rewards[self.human_seat]
            self.hands_completed += 1
            self.settled = True

    def public_view(self) -> dict:
        env = self.env
        human = env.observe(self.human_seat)
        # The env itself never restricts which seat observe() reveals; the
        # caller is responsible for only looking at the AI's cards once the
        # hand is genuinely over and did not end in a fold, same trust model
        # as the Kuhn interface's ai_card handling.
        folded = bool(self.events) and self.events[-1]["action"] == "fold"
        showdown = env.terminal and not folded
        ai_hole = env.observe(1 - self.human_seat).hole_cards if showdown else None
        return {
            "hand_number": self.hand_number,
            "hands_completed": self.hands_completed,
            "human_seat": self.human_seat,
            "is_button": env.button == self.human_seat,
            "round": _STREET_NAMES[env.round],
            "human_hole_cards": [_card_view(card) for card in human.hole_cards],
            "community_cards": [_card_view(card) for card in env.community_cards],
            "ai_hole_cards": [_card_view(card) for card in ai_hole] if ai_hole else None,
            "human_hand_category": (_category_name((*human.hole_cards, *env.community_cards))
                                    if showdown else None),
            "ai_hand_category": (_category_name((*ai_hole, *env.community_cards))
                                 if showdown else None),
            "pot": env.pot,
            "human_contribution": env.contributions[self.human_seat],
            "ai_contribution": env.contributions[1 - self.human_seat],
            "to_call": human.to_call,
            "bet_size": env.bet_size,
            "history": list(self.events),
            "turn": sum(len(street) for street in env.history),
            "legal_actions": [action.name.lower() for action in human.legal_actions],
            "terminal": env.terminal,
            "folded": folded if env.terminal else None,
            "result": env.rewards[self.human_seat] if env.terminal else None,
            "net_chips": self.net_chips,
        }


def create_app(*, checkpoint: Path = DEFAULT_CHECKPOINT, policy=None,
               seed: int | None = None) -> Flask:
    """Create an in-memory local game. Cookies contain only opaque session IDs."""
    if policy is None:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing policy checkpoint: {checkpoint}")
        policy = load_policy(checkpoint)

    app = Flask(__name__)
    app.secret_key = secrets.token_bytes(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    games: dict[str, GameState] = {}
    lock = RLock()

    def play_ai(state: GameState) -> None:
        while not state.env.terminal and state.env.current_player != state.human_seat:
            observation = state.env.observe(state.env.current_player)
            street = state.env.round
            action = policy.act(observation)
            state.events.append({"actor": "AI", "action": action.name.lower(), "street": street})
            state.env.step(action)
        state.settle()

    def deal_hand(state: GameState) -> None:
        state.env.reset()
        if hasattr(policy, "start_hand"):
            policy.start_hand(1 - state.human_seat)
        play_ai(state)

    def current_game() -> GameState:
        game_id = session.get("game_id")
        if game_id not in games:
            game_id = secrets.token_urlsafe(24)
            session["game_id"] = game_id
            session["csrf_token"] = secrets.token_urlsafe(24)
            env = HoldemPoker(seed if seed is not None else secrets.randbits(64))
            state = GameState(env)
            deal_hand(state)
            games[game_id] = state
        return games[game_id]

    def valid_post() -> bool:
        token = request.headers.get("X-CSRF-Token", "")
        expected = session.get("csrf_token", "")
        return bool(token and expected and secrets.compare_digest(token, expected))

    @app.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return render_template("holdem.html")

    @app.get("/api/state")
    def state():
        with lock:
            game = current_game()
            return jsonify({**game.public_view(), "csrf_token": session["csrf_token"]})

    @app.post("/api/action")
    def action():
        if not request.is_json or not valid_post():
            return jsonify(error="Invalid game request."), 400
        data = request.get_json(silent=True) or {}
        with lock:
            game = current_game()
            if game.env.terminal or game.env.current_player != game.human_seat:
                return jsonify(error="This hand is no longer awaiting your action."), 409
            if (data.get("hand_number") != game.hand_number or
                    data.get("turn") != sum(len(street) for street in game.env.history)):
                return jsonify(error="The hand has changed. Refresh the game state."), 409
            try:
                chosen = Action[data.get("action", "").upper()]
            except (KeyError, AttributeError):
                return jsonify(error="Choose a listed action."), 400
            if chosen not in game.env.legal_actions:
                return jsonify(error="That action is not legal now."), 400
            game.events.append({"actor": "You", "action": chosen.name.lower(),
                               "street": game.env.round})
            game.env.step(chosen)
            play_ai(game)
            game.settle()
            return jsonify(game.public_view())

    @app.post("/api/new-hand")
    def new_hand():
        if not request.is_json or not valid_post():
            return jsonify(error="Invalid game request."), 400
        data = request.get_json(silent=True) or {}
        with lock:
            game = current_game()
            if not game.env.terminal or data.get("hand_number") != game.hand_number:
                return jsonify(error="Finish the current hand first."), 409
            # human_seat stays fixed. The environment's own reset() already
            # alternates the button every hand (_hands_dealt % 2); toggling
            # human_seat here too used to move in lockstep with it, so the
            # human was the button on every single hand and never saw the
            # big blind's preflop check option.
            game.hand_number += 1
            game.events = []
            game.settled = False
            deal_hand(game)
            return jsonify(game.public_view())

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    create_app(checkpoint=args.checkpoint).run(host="127.0.0.1", port=args.port,
                                               debug=False)


if __name__ == "__main__":
    main()
