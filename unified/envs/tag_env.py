import os
import traceback
import numpy as np
import multiprocessing as mp
from pettingzoo.mpe import simple_tag_v3


class MPEWrapper:
    def __init__(self, env_name="simple_tag"):
        self.env = simple_tag_v3.parallel_env(
            num_good=1,
            num_adversaries=2,
            num_obstacles=2,
            max_cycles=100,
            continuous_actions=False,
        )
        self.env.reset()
        self.agents = self.env.agents
        self.num_players = len(self.agents)

        self.max_obs_dim = 0
        self.max_action_dim = 0
        for agent in self.agents:
            obs_shape = self.env.observation_space(agent).shape[0]
            act_shape = self.env.action_space(agent).n
            if obs_shape > self.max_obs_dim:
                self.max_obs_dim = obs_shape
            if act_shape > self.max_action_dim:
                self.max_action_dim = act_shape
        self.active_mask_buf = np.ones(self.num_players, dtype=np.float32)

    def get_input_dim(self):
        return int(self.max_obs_dim + self.max_action_dim)

    def _pad_obs(self, obs_dict):
        obs_stack = []
        for agent in self.agents:
            raw = obs_dict[agent]
            if len(raw) < self.max_obs_dim:
                pad = np.zeros(self.max_obs_dim - len(raw), dtype=np.float32)
                raw = np.concatenate([raw, pad])
            mask = np.zeros(self.max_action_dim, dtype=np.float32)
            mask[: self.env.action_space(agent).n] = 1.0
            obs_stack.append(np.concatenate([raw, mask]).astype(np.float32))
        return np.stack(obs_stack)

    def reset(self):
        o, _ = self.env.reset()
        return self._pad_obs(o), self.active_mask_buf.copy()

    def step(self, actions):
        act_d = {a: int(actions[i]) for i, a in enumerate(self.agents)}
        no, rew, term, trunc, _ = self.env.step(act_d)
        done = any(term.values()) or any(trunc.values())
        r = np.array([rew[a] for a in self.agents], dtype=np.float32) * 0.1
        return self._pad_obs(no), r, done, self.active_mask_buf.copy(), {}

    def close(self):
        self.env.close()


class CloudpickleWrapper:
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle
        self.x = pickle.loads(ob)


def vec_worker(remote, parent_remote, env_fn_wrapper, num_envs):
    os.environ["OMP_NUM_THREADS"] = "1"
    parent_remote.close()
    envs = []
    try:
        envs = [env_fn_wrapper.x() for _ in range(num_envs)]
        while True:
            try:
                cmd, data = remote.recv()
            except EOFError:
                break

            if cmd == "step":
                results = [env.step(d) for env, d in zip(envs, data)]
                obs, rew, done, active, _ = zip(*results)
                obs, active = list(obs), list(active)
                for i, d in enumerate(done):
                    if d:
                        obs[i], active[i] = envs[i].reset()
                remote.send((np.stack(obs), np.stack(rew), np.stack(done), np.stack(active)))
            elif cmd == "reset":
                results = [env.reset() for env in envs]
                obs, active = zip(*results)
                remote.send((np.stack(obs), np.stack(active)))
            elif cmd == "close":
                remote.close()
                break
    except Exception as exc:
        print(f"VecWorker Error: {exc}")
        traceback.print_exc()
        raise
    finally:
        for env in envs:
            env.close()


GLOBAL_ENV_NAME = "simple_tag"


def make_env():
    return MPEWrapper(GLOBAL_ENV_NAME)


class ParallelEnv:
    def __init__(self, total_envs, num_workers=2, env_name="simple_tag"):
        global GLOBAL_ENV_NAME
        GLOBAL_ENV_NAME = env_name
        if total_envs % num_workers != 0:
            raise ValueError("total_envs must be divisible by num_workers for ParallelEnv.")
        self.num_workers = num_workers
        self.envs_per_worker = total_envs // num_workers
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(num_workers)])
        self.ps = [
            mp.Process(
                target=vec_worker,
                args=(wr, r, CloudpickleWrapper(make_env), self.envs_per_worker),
            )
            for wr, r in zip(self.work_remotes, self.remotes)
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step(self, actions):
        chunks = np.array_split(actions, self.num_workers, axis=0)
        for remote, chunk in zip(self.remotes, chunks):
            remote.send(("step", chunk))
        results = [remote.recv() for remote in self.remotes]
        return [np.concatenate(x) for x in zip(*results)]

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        results = [remote.recv() for remote in self.remotes]
        return [np.concatenate(x) for x in zip(*results)]

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join(timeout=1.0)
