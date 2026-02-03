from unified.envs.hanabi.Hanabi_Env import HanabiEnv


class _ArgsShim:
    def __init__(self, hanabi_name, num_agents, seed, use_obs_instead_of_state=False):
        self.hanabi_name = hanabi_name
        self.num_agents = num_agents
        self.seed = seed
        self.use_obs_instead_of_state = use_obs_instead_of_state


def make_env(hanabi_name="Hanabi-Full-Minimum", num_agents=2, seed=1, use_obs_instead_of_state=False):
    args = _ArgsShim(
        hanabi_name=hanabi_name,
        num_agents=num_agents,
        seed=seed,
        use_obs_instead_of_state=use_obs_instead_of_state,
    )
    env = HanabiEnv(args, seed)
    env.seed(seed)
    return env
