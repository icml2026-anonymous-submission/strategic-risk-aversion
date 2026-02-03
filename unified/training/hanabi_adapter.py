from unified.training.interfaces import EnvAdapter
from unified.envs.hanabi.Hanabi_Env import HanabiEnv
from unified.envs.hanabi.env_wrappers import ChooseSubprocVecEnv, ChooseDummyVecEnv


class HanabiAdapter(EnvAdapter):
    """Adapter for Hanabi envs (turn-based). Intended for parity, not used by shared trainer."""

    def __init__(self, hanabi_name="Hanabi-Very-Small", num_agents=2, seed=1, n_rollout_threads=1):
        class _Args:
            pass

        args = _Args()
        args.hanabi_name = hanabi_name
        args.num_agents = num_agents
        args.seed = seed
        args.use_obs_instead_of_state = False
        args.n_rollout_threads = n_rollout_threads
        args.env_name = "Hanabi"

        def get_env_fn(rank):
            def init_env():
                env = HanabiEnv(args, (args.seed + rank * 1000))
                env.seed(args.seed + rank * 1000)
                return env

            return init_env

        if n_rollout_threads == 1:
            self.env = ChooseDummyVecEnv([get_env_fn(0)])
        else:
            self.env = ChooseSubprocVecEnv([get_env_fn(i) for i in range(n_rollout_threads)])

        self.num_envs = n_rollout_threads
        self.num_agents = num_agents
        # shapes are list-wrapped in Hanabi env; flatten
        self.obs_dim = self.env.observation_space[0][0]
        self.action_dim = self.env.action_space[0].n

    def reset(self):
        obs, share_obs, available_actions = self.env.reset()
        return obs, available_actions

    def step(self, actions):
        return self.env.step(actions)

    def close(self):
        self.env.close()
