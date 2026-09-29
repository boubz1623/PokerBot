"""A stochastic Kuhn policy over legal actions, independent of exploration."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.env.kuhn_poker import Action, Observation
from src.rl.encoding import ACTION_SIZE, ENCODING_VERSION, STATE_SIZE, encode, legal_mask
from src.rl import leduc_encoding, holdem_encoding


@dataclass(frozen=True)
class PolicyConfig:
    hidden_size: int = 32
    learning_rate: float = 0.001
    game: str = "kuhn"

    def __post_init__(self):
        if self.hidden_size < 1 or self.learning_rate <= 0:
            raise ValueError("Invalid policy network configuration")
        if self.game not in ("kuhn", "leduc", "holdem"):
            raise ValueError("game must be kuhn, leduc, or holdem")


class PolicyNetwork(nn.Module):
    def __init__(self, hidden_size: int, state_size: int = STATE_SIZE,
                 action_size: int = ACTION_SIZE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layers(states)


class NeuralPolicy:
    def __init__(self, config: PolicyConfig | None = None, seed: int = 0):
        self.config = config or PolicyConfig()
        self._rng = random.Random(seed)
        self.encoding = {"kuhn": None, "leduc": leduc_encoding,
                         "holdem": holdem_encoding}[self.config.game]
        state_size = self.encoding.STATE_SIZE if self.encoding else STATE_SIZE
        action_size = self.encoding.ACTION_SIZE if self.encoding else ACTION_SIZE
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = PolicyNetwork(self.config.hidden_size, state_size, action_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        self.updates = 0

    @torch.no_grad()
    def action_probabilities(self, observation: Observation) -> dict[Action, Fraction]:
        if not observation.legal_actions:
            raise ValueError("Expected an active decision observation")
        encoder = self.encoding.encode if self.encoding else encode
        masker = self.encoding.legal_mask if self.encoding else legal_mask
        state = torch.from_numpy(encoder(observation))
        mask = torch.from_numpy(masker(observation))
        logits = self.network(state).masked_fill(~mask, -torch.inf)
        probabilities = torch.softmax(logits, dim=-1)
        legal = observation.legal_actions
        values = [Fraction(str(float(probabilities[int(action)]))) for action in legal[:-1]]
        values.append(1 - sum(values))
        return dict(zip(legal, values))

    def act(self, observation: Observation) -> Action:
        probabilities = self.action_probabilities(observation)
        threshold = self._rng.random()
        cumulative = 0.0
        for action, probability in probabilities.items():
            cumulative += float(probability)
            if threshold < cumulative:
                return action
        return observation.legal_actions[-1]

    def learn(self, states: np.ndarray, masks: np.ndarray, actions: np.ndarray,
              targets: np.ndarray | None = None) -> float:
        """Fit chosen best-response actions, or full teacher distributions."""
        if len(states) == 0:
            raise ValueError("Training batch must not be empty")
        state_tensor = torch.as_tensor(states, dtype=torch.float32)
        mask_tensor = torch.as_tensor(masks, dtype=torch.bool)
        action_tensor = torch.as_tensor(actions, dtype=torch.long)
        if not torch.all(mask_tensor.any(dim=1)) or not torch.all(
            mask_tensor.gather(1, action_tensor[:, None])
        ):
            raise ValueError("Every sample requires a legal chosen action")
        logits = self.network(state_tensor).masked_fill(~mask_tensor, -torch.inf)
        log_probabilities = F.log_softmax(logits, dim=-1)
        if targets is None:
            loss = F.nll_loss(log_probabilities, action_tensor)
        else:
            target_tensor = torch.as_tensor(targets, dtype=torch.float32)
            if target_tensor.shape != log_probabilities.shape or not torch.allclose(
                target_tensor.sum(dim=1), torch.ones(len(states)), atol=1e-5
            ) or torch.any(target_tensor[~mask_tensor] != 0):
                raise ValueError("Invalid target action distributions")
            loss = -(target_tensor * log_probabilities.masked_fill(~mask_tensor, 0)).sum(dim=1).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def save(self, path: str | Path, *, hands: int = 0):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1,
                    "encoding_version": (self.encoding.ENCODING_VERSION if self.encoding
                                         else ENCODING_VERSION),
                    "config": asdict(self.config), "hands": hands,
                    "network": self.network.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "updates": self.updates}, path)

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "NeuralPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = PolicyConfig(**checkpoint["config"])
        expected_encoding = {"kuhn": ENCODING_VERSION,
                             "leduc": leduc_encoding.ENCODING_VERSION,
                             "holdem": holdem_encoding.ENCODING_VERSION}[config.game]
        if checkpoint["format_version"] != 1 or checkpoint["encoding_version"] != expected_encoding:
            raise ValueError("Unsupported policy checkpoint")
        agent = cls(config, seed)
        agent.network.load_state_dict(checkpoint["network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.updates = checkpoint["updates"]
        agent.network.eval()
        return agent
