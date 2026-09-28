"""A small CPU PyTorch DQN with explicit masked Bellman updates."""

from dataclasses import asdict, dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from src.env.kuhn_poker import Action, Observation
from src.rl.encoding import ACTION_SIZE, ENCODING_VERSION, STATE_SIZE, encode, legal_mask
from src.env.leduc_poker import Action as LeducAction
from src.rl import leduc_encoding
from src.rl.replay_buffer import Transition


@dataclass(frozen=True)
class DQNConfig:
    hidden_size: int = 32
    learning_rate: float = 0.001
    gamma: float = 1.0
    target_update_steps: int = 200
    game: str = "kuhn"

    def __post_init__(self):
        if self.hidden_size < 1 or self.learning_rate <= 0:
            raise ValueError("hidden_size and learning_rate must be positive")
        if not 0 <= self.gamma <= 1 or self.target_update_steps < 1:
            raise ValueError("Invalid discount or target update interval")
        if self.game not in ("kuhn", "leduc"):
            raise ValueError("game must be kuhn or leduc")


class QNetwork(nn.Module):
    def __init__(self, hidden_size: int, state_size: int = STATE_SIZE,
                 action_size: int = ACTION_SIZE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


@torch.no_grad()
def bellman_targets(target_network: nn.Module, rewards: torch.Tensor,
                    next_states: torch.Tensor, dones: torch.Tensor,
                    next_masks: torch.Tensor, gamma: float) -> torch.Tensor:
    # Terminal states have no legal actions. Do not take max(-inf) and then
    # multiply by zero: that would produce NaN. Bootstrap only live states.
    next_values = torch.zeros_like(rewards)
    live = ~dones
    if live.any():
        if not next_masks[live].any(dim=1).all():
            raise ValueError("Nonterminal transitions require a legal next action")
        q = target_network(next_states[live])
        next_values[live] = q.masked_fill(~next_masks[live], -torch.inf).max(dim=1).values
    return rewards + gamma * next_values


class DQNAgent:
    def __init__(self, config: DQNConfig | None = None, seed: int = 0):
        self.config = config or DQNConfig()
        self._rng = random.Random(seed)
        self.encoding = leduc_encoding if self.config.game == "leduc" else None
        state_size = leduc_encoding.STATE_SIZE if self.encoding else STATE_SIZE
        action_size = leduc_encoding.ACTION_SIZE if self.encoding else ACTION_SIZE
        # Reproducible initialization without altering the caller's torch RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = QNetwork(self.config.hidden_size, state_size, action_size)
            self.target = QNetwork(self.config.hidden_size, state_size, action_size)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate)
        # MSE fits expected chip returns directly, including stochastic payoffs.
        self.loss_function = nn.MSELoss()
        self.updates = 0

    @torch.no_grad()
    def q_values(self, observation: Observation) -> np.ndarray:
        encoder = self.encoding.encode if self.encoding else encode
        return self.online(torch.from_numpy(encoder(observation))).numpy().copy()

    def act(self, observation: Observation, epsilon: float = 0.0) -> Action:
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1]")
        if not observation.legal_actions:
            raise ValueError("Agent needs an active decision observation")
        if epsilon > 0 and self._rng.random() < epsilon:
            return self._rng.choice(observation.legal_actions)
        values = self.q_values(observation)
        mask = self.encoding.legal_mask(observation) if self.encoding else legal_mask(observation)
        values[~mask] = -np.inf
        action_class = LeducAction if self.encoding else Action
        return action_class(int(np.argmax(values)))

    def learn(self, batch: list[Transition]) -> float:
        states = torch.from_numpy(np.stack([t.state for t in batch]))
        actions = torch.tensor([t.action for t in batch], dtype=torch.long)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.stack([t.next_state for t in batch]))
        dones = torch.tensor([t.done for t in batch], dtype=torch.bool)
        next_masks = torch.from_numpy(np.stack([t.next_legal_mask for t in batch]))
        predictions = self.online(states).gather(1, actions[:, None]).squeeze(1)
        targets = bellman_targets(self.target, rewards, next_states, dones,
                                  next_masks, self.config.gamma)
        loss = self.loss_function(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str | Path, *, episode: int = 0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 1,
            "encoding_version": (leduc_encoding.ENCODING_VERSION if self.encoding
                                 else ENCODING_VERSION),
            "config": asdict(self.config), "episode": episode,
            "online": self.online.state_dict(), "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(), "updates": self.updates,
        }, path)

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "DQNAgent":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = DQNConfig(**checkpoint["config"])
        expected_encoding = (leduc_encoding.ENCODING_VERSION if config.game == "leduc"
                             else ENCODING_VERSION)
        if checkpoint["format_version"] != 1 or checkpoint["encoding_version"] != expected_encoding:
            raise ValueError("Unsupported checkpoint format or state encoding")
        agent = cls(config, seed)
        agent.online.load_state_dict(checkpoint["online"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.updates = checkpoint["updates"]
        agent.online.eval()
        return agent
