#!/usr/bin/env python
"""
Evaluate a 4-player Hanabi game where agents 0 & 1 share one policy and agents 2 & 3 share another.

Usage example:
python -m unified.runner.hanabi.eval.eval_hanabi_4p_shared \
  --actor_paths_team_a /path/to/policy_a.pt \
  --actor_paths_team_b /path/to/policy_b.pt \
  --hanabi_name Hanabi-Full-Minimal --eval_episodes 50 --episode_length 50
"""

import argparse
import os
import copy
from pathlib import Path

import numpy as np
import torch
import matplotlib
import pickle
from pathlib import Path

matplotlib.use("Agg")

from unified.runner.hanabi.config import get_config
from unified.envs.hanabi.Hanabi_Env import HanabiEnv
from unified.envs.hanabi.env_wrappers import ChooseDummyVecEnv
from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy
from unified.runner.hanabi.eval.cross_play_plot import plot_cross_play_heatmap, save_matrix_pickle


def parse_paths(arg: str):
    if arg is None:
        return []
    p = Path(arg)
    if p.exists() and p.is_file() and p.suffix.lower() == ".txt":
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]
    return [x.strip() for x in arg.split(",") if x.strip()]


def make_env(all_args):
    def get_env_fn(rank):
        def init_env():
            env = HanabiEnv(all_args, (all_args.seed + rank * 1000))
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    return ChooseDummyVecEnv([get_env_fn(0)])


def load_actor(all_args, envs, actor_path, device, use_recurrent=False):
    tmp_args = copy.copy(all_args)
    tmp_args.use_recurrent_policy = use_recurrent
    tmp_args.use_naive_recurrent_policy = use_recurrent
    share_observation_space = envs.share_observation_space[0] if tmp_args.use_centralized_V else envs.observation_space[0]
    policy = Policy(tmp_args,
                    envs.observation_space[0],
                    share_observation_space,
                    envs.action_space[0],
                    device=device)
    if not os.path.exists(actor_path):
        raise FileNotFoundError(f"Actor path does not exist: {actor_path}")
    policy.actor.load_state_dict(torch.load(actor_path, map_location=device))
    policy.actor.eval()
    return policy.actor


@torch.no_grad()
def eval_match(all_args, envs, actor_team_a, actor_team_b, device):
    """Run episodes where players 0/1 use actor_team_a and players 2/3 use actor_team_b."""
    num_agents = all_args.num_agents
    assert num_agents == 4, "This evaluator is fixed to 4-player Hanabi."

    reset_choose = np.ones(all_args.n_eval_rollout_threads, dtype=bool)
    obs, share_obs, available_actions = envs.reset(reset_choose)
    share_obs = share_obs if all_args.use_centralized_V else obs

    rnn_states = np.zeros((all_args.n_eval_rollout_threads, num_agents, all_args.recurrent_N, all_args.hidden_size), dtype=np.float32)
    masks = np.ones((all_args.n_eval_rollout_threads, num_agents, 1), dtype=np.float32)

    ep_reward_sum = np.zeros((all_args.n_eval_rollout_threads, num_agents), dtype=np.float32)
    total_reward = np.zeros(num_agents, dtype=np.float32)
    completed_episodes = 0

    while completed_episodes < all_args.eval_episodes:
        current_players = obs[:, -num_agents:].argmax(axis=1) if (obs.ndim == 2 and obs.shape[1] >= num_agents) else np.zeros(all_args.n_eval_rollout_threads, dtype=np.int64)
        actions_selected = np.zeros((all_args.n_eval_rollout_threads, 1), dtype=np.int64)

        for env_id, current_player in enumerate(current_players):
            agent_obs = obs[env_id:env_id + 1] if obs.ndim == 2 else obs[env_id, current_player:current_player + 1]
            agent_share_obs = share_obs[env_id:env_id + 1] if share_obs.ndim == 2 else share_obs[env_id, current_player:current_player + 1]
            if available_actions is not None:
                agent_avail = available_actions[env_id:env_id + 1] if available_actions.ndim == 2 else available_actions[env_id, current_player:current_player + 1]
            else:
                agent_avail = None

            actor = actor_team_a if current_player in (0, 1) else actor_team_b
            rnn = rnn_states[env_id:env_id + 1, current_player]
            mask = masks[env_id:env_id + 1, current_player]

            action_out, _, rnn_out = actor(
                agent_obs,
                rnn,
                mask,
                agent_avail,
                deterministic=all_args.deterministic_eval,
            )
            rnn_states[env_id:env_id + 1, current_player] = rnn_out.cpu().numpy()

            action_np = action_out.detach().cpu().numpy().squeeze(-1)
            if action_np.ndim == 0:
                action_np = np.array([action_np])
            if all_args.varepsilon > 0 and agent_avail is not None and agent_avail.size > 0:
                if np.random.rand() < all_args.varepsilon:
                    legal = np.where(agent_avail.squeeze(0) == 1)[0]
                    if legal.size > 0:
                        action_np[0] = np.random.choice(legal)

            actions_selected[env_id, 0] = action_np[0]

        obs, share_obs, rewards, dones, infos, available_actions = envs.step(actions_selected)
        rewards = np.asarray(rewards)
        if rewards.ndim > 2:
            rewards = rewards.sum(axis=-1)
        if rewards.ndim == 3 and rewards.shape[-1] == 1:
            rewards = rewards.squeeze(-1)
        if rewards.ndim == 1:
            rewards = np.repeat(rewards[:, None], num_agents, axis=1)
        share_obs = share_obs if all_args.use_centralized_V else obs
        ep_reward_sum += rewards

        done_envs = dones if dones.ndim == 1 else dones.any(axis=1)
        if done_envs.any():
            total_reward += ep_reward_sum[done_envs].sum(axis=0)
            completed_episodes += done_envs.sum()
            rnn_states[done_envs] = 0
            masks[done_envs] = 0
            ep_reward_sum[done_envs] = 0
            if completed_episodes >= all_args.eval_episodes:
                break
            obs_reset, share_obs_reset, available_actions_reset = envs.reset(done_envs.astype(bool))
            obs[done_envs] = obs_reset
            share_obs[done_envs] = share_obs_reset if all_args.use_centralized_V else obs_reset
            if available_actions is not None:
                available_actions[done_envs] = available_actions_reset

    return total_reward / max(1, all_args.eval_episodes)


def build_parser():
    parser = get_config()
    parser.add_argument("--actor_paths_ippo", type=str, required=True, help="Comma/line-separated PPO (Class A) checkpoints.")
    parser.add_argument("--actor_paths_risk", type=str, required=True, help="Comma/line-separated Risk-averse (Class B) checkpoints.")
    parser.add_argument("--use_recurrent_a", action="store_true", default=False, help="Team A uses RNN policy.")
    parser.add_argument("--use_recurrent_b", action="store_true", default=False, help="Team B uses RNN policy.")
    parser.add_argument("--hanabi_name", type=str, default="Hanabi-Full", help="Hanabi env name.")
    parser.add_argument("--num_agents", type=int, default=4, help="Fixed to 4 for this evaluator.")
    parser.add_argument("--varepsilon", type=float, default=0.0, help="Epsilon for random legal action override.")
    parser.add_argument("--deterministic_eval", action="store_true", default=False, help="Use greedy actions.")
    parser.add_argument("--heatmap_path", type=str, default="logs/hanabi_4p_cross_play.png", help="Output heatmap path.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Force 4-agent decentralised setup
    args.env_name = "Hanabi"
    args.use_centralized_V = False
    args.share_policy = False
    args.n_eval_rollout_threads = 1
    args.num_agents = 4

    device = torch.device("cuda:0" if args.cuda and torch.cuda.is_available() else "cpu")
    envs = make_env(args)

    paths_ippo = parse_paths(args.actor_paths_ippo)
    paths_risk = parse_paths(args.actor_paths_risk)
    if len(paths_ippo) == 0 or len(paths_risk) == 0:
        raise ValueError("actor_paths_ippo and actor_paths_risk must each contain at least one path.")

    labels_all = ["PPO"] * len(paths_ippo) + ["RQE"] * len(paths_risk)
    paths_all = paths_ippo + paths_risk
    total = len(paths_all)
    results = np.zeros((total, total), dtype=np.float32)

    for i, path_a in enumerate(paths_all):
        actor_a = load_actor(args, envs, path_a, device, args.use_recurrent_a)
        for j, path_b in enumerate(paths_all):
            actor_b = load_actor(args, envs, path_b, device, args.use_recurrent_b)
            avg_rewards = eval_match(args, envs, actor_a, actor_b, device)
            team_a_mean = avg_rewards[:2].mean()
            team_b_mean = avg_rewards[2:].mean()
            results[i, j] = team_a_mean
            print(f"[{i},{j}] {Path(path_a).name} (agents0/1) vs {Path(path_b).name} (agents2/3): "
                  f"TeamA={team_a_mean:.3f}, TeamB={team_b_mean:.3f}")

    print("Cross/self-play matrix (rows = agents0/1 policy, cols = agents2/3 policy) storing TeamA mean reward:")
    np.set_printoptions(precision=3, suppress=True)
    print(results)

    plot_cross_play_heatmap(results, labels_all, labels_all, args.heatmap_path)
    save_matrix_pickle(results, args.heatmap_path)

    envs.close()


if __name__ == "__main__":
    main()
