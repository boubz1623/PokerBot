"""PyTorch regressor for action-aligned sampled counterfactual advantages."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.rl import encoding, leduc_encoding, holdem_encoding


@dataclass(frozen=True)
class AdvantageConfig:
    game: str = "kuhn"
    hidden_size: int = 64
    learning_rate: float = 0.001

    def __post_init__(self):
        if self.game not in ("kuhn", "leduc", "holdem") or self.hidden_size < 1 or self.learning_rate <= 0:
            raise ValueError("Invalid advantage network configuration")


class AdvantageNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_size: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(state_size, hidden_size), nn.ReLU(),
                                    nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                                    nn.Linear(hidden_size, action_size))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layers(states)


class AdvantageModel:
    def __init__(self, config: AdvantageConfig, seed: int = 0):
        self.config = config
        self.encoding = {"kuhn": encoding, "leduc": leduc_encoding,
                         "holdem": holdem_encoding}[config.game]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = AdvantageNetwork(self.encoding.STATE_SIZE,
                                            self.encoding.ACTION_SIZE, config.hidden_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(),
                                          lr=config.learning_rate)
        self.updates = 0

    def learn(self, states: np.ndarray, masks: np.ndarray,
              targets: np.ndarray, weights: np.ndarray | None = None) -> float:
        if (states.ndim != 2 or states.shape[1] != self.encoding.STATE_SIZE or
                masks.shape != targets.shape or
                masks.shape != (len(states), self.encoding.ACTION_SIZE) or
                len(states) == 0 or not masks.any(axis=1).all() or
                not np.isfinite(targets).all() or np.any(targets[~masks] != 0)):
            raise ValueError("Invalid advantage batch")
        self.network.train()
        predictions = self.network(torch.as_tensor(states, dtype=torch.float32))
        target_tensor = torch.as_tensor(targets, dtype=torch.float32)
        mask_tensor = torch.as_tensor(masks, dtype=torch.float32)
        # Normalize per decision so two- and three-action nodes weigh equally.
        per_sample = (((predictions - target_tensor).square() * mask_tensor).sum(dim=1) /
                      mask_tensor.sum(dim=1))
        if weights is not None:
            if (weights.shape != (len(states),) or
                    not np.isfinite(weights).all() or np.any(weights <= 0)):
                raise ValueError("Invalid advantage weights")
            weight_tensor = torch.as_tensor(weights, dtype=torch.float32)
            loss = (per_sample * weight_tensor).sum() / weight_tensor.sum()
        else:
            loss = per_sample.mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    @torch.no_grad()
    def predict_batch(self, states: np.ndarray) -> np.ndarray:
        if states.ndim != 2 or states.shape[1] != self.encoding.STATE_SIZE:
            raise ValueError("Invalid state batch")
        self.network.eval()
        return self.network(torch.as_tensor(states, dtype=torch.float32)).numpy()

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "config": asdict(self.config),
                    "encoding_version": self.encoding.ENCODING_VERSION,
                    "network": self.network.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "updates": self.updates}, path)

    @classmethod
    def load(cls, path: str | Path, seed: int = 0) -> "AdvantageModel":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = AdvantageConfig(**saved["config"])
        model = cls(config, seed)
        if saved["format_version"] != 1 or saved["encoding_version"] != model.encoding.ENCODING_VERSION:
            raise ValueError("Unsupported advantage checkpoint")
        model.network.load_state_dict(saved["network"])
        model.optimizer.load_state_dict(saved["optimizer"])
        model.updates = saved["updates"]
        model.network.eval()
        return model
