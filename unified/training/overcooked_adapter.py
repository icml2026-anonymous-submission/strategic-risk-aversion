import numpy as np

from unified.envs.overcooked_env import CoopCookingEnv, ParallelVectorEnv
from unified.training.interfaces import EnvAdapter, StepResult


class OvercookedAdapter(EnvAdapter):
    def __init__(self, num_envs=8):
        self.env = ParallelVectorEnv([lambda: CoopCookingEnv() for _ in range(num_envs)])
        self.num_envs = num_envs
        self.num_agents = 2
        self.obs_dim = 8
        self.action_dim = 5

    def reset(self):
        obs = self.env.reset()
        return obs, None

    def step(self, actions: np.ndarray) -> StepResult:
        obs, rew, done = self.env.step(actions)
        return StepResult(obs=np.asarray(obs), rewards=np.asarray(rew), dones=np.asarray(done), active=None)

    def close(self):
        self.env.close()
