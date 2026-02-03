import numpy as np

from unified.envs.tag_env import ParallelEnv, make_env
from unified.training.interfaces import EnvAdapter, StepResult


class MPEAdapter(EnvAdapter):
    def __init__(self, env_name="simple_tag", num_envs=64, num_workers=2):
        self.env = ParallelEnv(num_envs, num_workers, env_name)
        dummy = make_env()
        self.obs_dim = dummy.max_obs_dim
        self.action_dim = dummy.max_action_dim
        self.num_agents = dummy.num_players
        dummy.close()
        self.num_envs = num_envs

    def reset(self):
        obs, active = self.env.reset()
        return obs, active

    def step(self, actions: np.ndarray) -> StepResult:
        obs, rew, done, active = self.env.step(actions)
        return StepResult(obs=np.asarray(obs), rewards=np.asarray(rew), dones=np.asarray(done), active=np.asarray(active))

    def close(self):
        self.env.close()
