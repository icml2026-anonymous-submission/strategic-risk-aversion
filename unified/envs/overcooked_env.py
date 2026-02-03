import numpy as np
import gymnasium as gym
from gymnasium import spaces
import multiprocessing as mp
from numba import njit


@njit
def fast_step_logic(agent_pos, has_onion, onion_locs, onions_available, pot_loc, actions, grid_size=5):
    rewards = np.zeros(2, dtype=np.float32)
    moves = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=np.int32)

    move_penalty = 0.2
    collision_penalty = 2.0

    p0, p1 = 0, 1
    if np.random.random() < 0.5:
        p0, p1 = 1, 0
    order = np.array([p0, p1])

    for i in order:
        action = actions[i]
        if action != 4:
            rewards[i] -= move_penalty

        move = moves[action]
        curr_r, curr_c = agent_pos[i][0], agent_pos[i][1]

        prop_r = curr_r + move[0]
        if prop_r < 0:
            prop_r = 0
        elif prop_r >= grid_size:
            prop_r = grid_size - 1

        prop_c = curr_c + move[1]
        if prop_c < 0:
            prop_c = 0
        elif prop_c >= grid_size:
            prop_c = grid_size - 1

        if prop_r == pot_loc[0] and prop_c == pot_loc[1]:
            if has_onion[i] == 1:
                has_onion[i] = 0
                rewards[0] += 10.0
                rewards[1] += 10.0
            continue

        other = 1 - i
        if prop_r == agent_pos[other][0] and prop_c == agent_pos[other][1]:
            rewards[i] -= collision_penalty
            continue

        agent_pos[i][0] = prop_r
        agent_pos[i][1] = prop_c

        if has_onion[i] == 0:
            if onions_available[0] == 1 and agent_pos[i][0] == onion_locs[0][0] and agent_pos[i][1] == onion_locs[0][1]:
                has_onion[i] = 1
                onions_available[0] = 0
                rewards[0] += 1.0
                rewards[1] += 1.0
            elif onions_available[1] == 1 and agent_pos[i][0] == onion_locs[1][0] and agent_pos[i][1] == onion_locs[1][1]:
                has_onion[i] = 1
                onions_available[1] = 0
                rewards[0] += 1.0
                rewards[1] += 1.0

    respawn_prob = 0.2
    if onions_available[0] == 0 and np.random.random() < respawn_prob:
        onions_available[0] = 1
    if onions_available[1] == 0 and np.random.random() < respawn_prob:
        onions_available[1] = 1

    return agent_pos, has_onion, onions_available, rewards


@njit
def fast_get_obs(agent_pos, has_onion, onions_available):
    obs = np.empty(8, dtype=np.float32)
    obs[0] = agent_pos[0][0]
    obs[1] = agent_pos[0][1]
    obs[2] = has_onion[0]
    obs[3] = agent_pos[1][0]
    obs[4] = agent_pos[1][1]
    obs[5] = has_onion[1]
    obs[6] = onions_available[0]
    obs[7] = onions_available[1]
    return obs


class CoopCookingEnv(gym.Env):
    def __init__(self):
        self.grid_size = 5
        self.agents = [0, 1]
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(low=0, high=5, shape=(8,), dtype=np.float32)
        self.max_steps = 50
        self.reset()

    def reset(self):
        if np.random.random() < 0.5:
            self.agent_pos = np.array([[1, 0], [0, 1]], dtype=np.int32)
        else:
            self.agent_pos = np.array([[0, 1], [1, 0]], dtype=np.int32)

        self.has_onion = np.array([0, 0], dtype=np.int32)
        self.onion_locs = np.array([[3, 4], [4, 3]], dtype=np.int32)
        self.onions_available = np.array([1, 1], dtype=np.int32)
        self.pot_loc = np.array([2, 2], dtype=np.int32)
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        return fast_get_obs(self.agent_pos, self.has_onion, self.onions_available)

    def step(self, actions):
        self.agent_pos, self.has_onion, self.onions_available, rewards = fast_step_logic(
            self.agent_pos,
            self.has_onion,
            self.onion_locs,
            self.onions_available,
            self.pot_loc,
            np.array(actions, dtype=np.int32),
        )

        self.steps += 1
        done = self.steps >= self.max_steps
        return self._get_obs(), rewards, done, {}


class CloudpickleWrapper:
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle
        self.x = pickle.loads(ob)


def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, done, info = env.step(data)
            if done:
                ob = env.reset()
            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob = env.reset()
            remote.send(ob)
        elif cmd == "close":
            remote.close()
            break


class ParallelVectorEnv:
    def __init__(self, env_fns):
        self.num_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.num_envs)])
        self.ps = [
            mp.Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        results = [remote.recv() for remote in self.remotes]
        obs, rews, dones, infos = zip(*results)
        return (np.stack(obs), np.stack(rews), np.stack(dones))

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
