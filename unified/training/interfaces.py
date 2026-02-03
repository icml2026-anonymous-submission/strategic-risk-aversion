from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class StepResult:
    obs: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    active: Optional[np.ndarray] = None
    info: Optional[dict] = None


class EnvAdapter:
    """Common env interface for training loops."""

    num_envs: int
    num_agents: int
    obs_dim: int
    action_dim: int

    def reset(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError

    def step(self, actions: np.ndarray) -> StepResult:
        raise NotImplementedError

    def close(self) -> None:
        pass
