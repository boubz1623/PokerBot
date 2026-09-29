"""Local browser game against a saved PyTorch Kuhn policy."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import secrets
from threading import RLock

from flask import Flask, jsonify, render_template, request, session

from src.agents.neural_policy import NeuralPolicy
from src.env.kuhn_poker import Action, KuhnPoker


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/retrained_kuhn_deep_cfr/seed44/average_policy.pt"


@dataclass
class GameState:
    env: KuhnPoker
    human_seat: int = 0
    hand_number: int = 1
    hands_completed: int = 0
    net_chips: int = 0
    events: list[dict[str, str]] = field(default_factory=list)
    settled: bool = False

    def settle(self) -> None:
        if self.env.terminal and not self.settled:
            self.net_chips += self.env.rewards[self.human_seat]
            self.hands_completed += 1
            self.settled = True

    def public_view(self) -> dict:
        env = self.env
        human = env.observe(self.human_seat)
        showdown = env.terminal and env.history[-1] != Action.FOLD
        ai_card = env.observe(1 - self.human_seat).card.name.title() if showdown else None
        return {
            "hand_number": self.hand_number,
            "hands_completed": self.hands_completed,
            "human_seat": self.human_seat,
            "human_card": human.card.name.title(),
            "ai_card": ai_card,
            "pot": env.pot,
            "human_contribution": env.contributions[self.human_seat],
            "ai_contribution": env.contributions[1 - self.human_seat],
            "history": list(self.events),
            "turn": len(env.history),
            "legal_actions": [action.name.lower() for action in human.legal_actions],
            "terminal": env.terminal,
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
        policy = NeuralPolicy.load(checkpoint)
        if policy.config.game != "kuhn":
            raise ValueError("The human interface requires a Kuhn policy")

    app = Flask(__name__)
    app.secret_key = secrets.token_bytes(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    games: dict[str, GameState] = {}
    lock = RLock()

    def play_ai(state: GameState) -> None:
        while not state.env.terminal and state.env.current_player != state.human_seat:
            observation = state.env.observe(state.env.current_player)
            action = policy.act(observation)
            state.events.append({"actor": "AI", "action": action.name.lower()})
            state.env.step(action)
        state.settle()

    def current_game() -> GameState:
        game_id = session.get("game_id")
        if game_id not in games:
            game_id = secrets.token_urlsafe(24)
            session["game_id"] = game_id
            session["csrf_token"] = secrets.token_urlsafe(24)
            env = KuhnPoker(seed if seed is not None else secrets.randbits(64))
            env.reset()
            games[game_id] = GameState(env)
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
        return render_template("index.html")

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
            if data.get("hand_number") != game.hand_number or data.get("turn") != len(game.env.history):
                return jsonify(error="The hand has changed. Refresh the game state."), 409
            try:
                chosen = Action[data.get("action", "").upper()]
            except (KeyError, AttributeError):
                return jsonify(error="Choose a listed action."), 400
            if chosen not in game.env.legal_actions:
                return jsonify(error="That action is not legal now."), 400
            game.events.append({"actor": "You", "action": chosen.name.lower()})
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
            game.human_seat = 1 - game.human_seat
            game.hand_number += 1
            game.events = []
            game.settled = False
            game.env.reset()
            play_ai(game)
            return jsonify(game.public_view())

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    create_app(checkpoint=args.checkpoint).run(host="127.0.0.1", port=args.port,
                                               debug=False)


if __name__ == "__main__":
    main()
