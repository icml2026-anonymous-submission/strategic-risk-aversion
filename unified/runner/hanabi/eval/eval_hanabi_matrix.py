#!/usr/bin/env python
"""
Evaluate multiple Hanabi actors: group RQE vs group PPO.
Each pair (RQEi, PPOj) plays a 2-agent game (RQEi=agent1, PPOj=agent2). Results are saved as a heatmap.

Example:
  python -m unified.runner.hanabi.eval.eval_hanabi_matrix \
    --actor_paths_rqe rqe1.pt,rqe2.pt \
    --actor_paths_ppo ppo1.pt,ppo2.pt,ppo3.pt \
    --hanabi_name Hanabi-Full --num_agents 2 --eval_episodes 10 \
    --heatmap_path hanabi_matrix.png --cuda False
"""

import argparse
import os
from pathlib import Path
import numpy as np
import copy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import re

from unified.runner.hanabi.config import get_config
from unified.envs.hanabi.Hanabi_Env import HanabiEnv
from unified.envs.hanabi.env_wrappers import ChooseDummyVecEnv
from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy


def parse_paths(arg: str):
    """Allow comma-separated list or a text file with one path per line."""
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
def eval_pair(all_args, envs, actor_a, actor_b, device):
    """Evaluate a single pair actor_a (agent1) vs actor_b (agent2), returning per-episode average rewards."""
    num_agents = all_args.num_agents
    reset_choose = np.ones(all_args.n_eval_rollout_threads, dtype=bool)
    obs, share_obs, available_actions = envs.reset(reset_choose)
    share_obs = share_obs if all_args.use_centralized_V else obs

    rnn_states_a = np.zeros((all_args.n_eval_rollout_threads, all_args.recurrent_N, all_args.hidden_size), dtype=np.float32)
    rnn_states_b = np.zeros_like(rnn_states_a)
    masks = np.ones((all_args.n_eval_rollout_threads, num_agents, 1), dtype=np.float32)

    ep_reward_sum = np.zeros((all_args.n_eval_rollout_threads, num_agents), dtype=np.float32)
    total_reward = np.zeros(num_agents, dtype=np.float32)
    completed_episodes = 0

    # With n_eval_rollout_threads forced to 1 in main(), loop episodes sequentially and average.
    while completed_episodes < all_args.eval_episodes:
        # Choose the action that corresponds to the environment's current player.
        # HanabiEnv.reset/step append a one-hot turn indicator to the observation.
        if obs.ndim == 2 and obs.shape[1] >= num_agents:
            current_players = obs[:, -num_agents:].argmax(axis=1)
        else:
            current_players = np.zeros(all_args.n_eval_rollout_threads, dtype=np.int64)

        actions_selected = np.zeros((all_args.n_eval_rollout_threads, 1), dtype=np.int64)
        for env_id, current_player in enumerate(current_players):
            # Slice per-env obs/avail; if env returns only current-player obs (ndim==2) we keep it.
            if share_obs.ndim >= 3:
                agent_share_obs = share_obs[env_id, current_player:current_player + 1]
            else:
                agent_share_obs = share_obs[env_id:env_id + 1]
            if obs.ndim >= 3:
                agent_obs = obs[env_id, current_player:current_player + 1]
            else:
                agent_obs = obs[env_id:env_id + 1]
            if available_actions is not None:
                if available_actions.ndim >= 3:
                    agent_avail = available_actions[env_id, current_player:current_player + 1]
                else:
                    agent_avail = available_actions[env_id:env_id + 1]
            else:
                agent_avail = None

            if current_player == 0:
                action_out, _, rnn_out = actor_a(
                    agent_obs,
                    rnn_states_a[env_id:env_id + 1],
                    masks[env_id:env_id + 1, 0],
                    agent_avail,
                    deterministic=all_args.deterministic_eval,
                )
                rnn_states_a[env_id:env_id + 1] = rnn_out.cpu().numpy()
            else:
                action_out, _, rnn_out = actor_b(
                    agent_obs,
                    rnn_states_b[env_id:env_id + 1],
                    masks[env_id:env_id + 1, 1],
                    agent_avail,
                    deterministic=all_args.deterministic_eval,
                )
                rnn_states_b[env_id:env_id + 1] = rnn_out.cpu().numpy()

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

        if dones.ndim == 1:
            done_envs = dones
        else:
            done_envs = dones.any(axis=1)
        if done_envs.any():
            total_reward += ep_reward_sum[done_envs].sum(axis=0)
            completed_episodes += done_envs.sum()
            # reset everything
            rnn_states_a[done_envs] = 0
            rnn_states_b[done_envs] = 0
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


def _group_boundaries(labels):
    """Find start indices where label prefix changes (prefix = leading letters/_/-)."""
    boundaries = []
    prefixes = []
    last_prefix = None
    for idx, label in enumerate(labels):
        m = re.match(r"([A-Za-z_-]+)", label)
        prefix = m.group(1) if m else label
        if prefix != last_prefix:
            boundaries.append(idx)
            prefixes.append(prefix)
            last_prefix = prefix
    boundaries.append(len(labels))
    return boundaries, prefixes


def _group_centers(boundaries):
    return [0.5 * (boundaries[i] + boundaries[i + 1] - 1) for i in range(len(boundaries) - 1)]


def plot_heatmap(matrix, labels_a, labels_b, outfile, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.matshow(matrix, cmap="viridis", origin="lower")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)

    # Draw gridlines at group boundaries (matching risk_ablation style)
    xb, prefixes_b = _group_boundaries(labels_b)
    yb, prefixes_a = _group_boundaries(labels_a)
    for pos in xb:
        ax.axvline(x=pos - 0.5, color="black", linewidth=1)
    for pos in yb:
        ax.axhline(y=pos - 0.5, color="black", linewidth=1)

    # Bold outer border
    total_h = len(labels_a)
    total_w = len(labels_b)
    border = plt.Rectangle((-0.5, -0.5), total_w, total_h,
                           fill=False, edgecolor="black", linewidth=2)
    ax.add_patch(border)

    centers_x = _group_centers(xb)
    centers_y = _group_centers(yb)

    # Tick labels at group centers with single prefix to avoid repetition
    ax.set_xticks(centers_x, labels=prefixes_b, rotation=0, ha="center", fontsize=10)
    ax.set_yticks(centers_y, labels=prefixes_a, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    fig.tight_layout()

    plt.savefig(outfile, dpi=200)
    print(f"Saved heatmap to {outfile}")


def main():
    parser = get_config()
    parser.add_argument("--actor_paths_rqe", "--actor_paths_a", dest="actor_paths_rqe", type=str, default=None, help="Comma-separated list or txt file of RQE actor paths (agent1)")
    parser.add_argument("--actor_paths_ppo", "--actor_paths_b", dest="actor_paths_ppo", type=str, default=None, help="Comma-separated list or txt file of PPO actor paths (agent2)")
    parser.add_argument("--actor_paths_a_risk", type=str, default=None, help="Comma-separated list or txt file of Agent A risk-averse actor paths (agent1)")
    parser.add_argument("--actor_paths_a_ippo", type=str, default=None, help="Comma-separated list or txt file of Agent A IPPO actor paths (agent1)")
    parser.add_argument("--actor_paths_b_risk", type=str, default=None, help="Comma-separated list or txt file of Agent B risk-averse actor paths (agent2)")
    parser.add_argument("--actor_paths_b_ippo", type=str, default=None, help="Comma-separated list or txt file of Agent B IPPO actor paths (agent2)")
    parser.add_argument("--cross_only", action="store_true", default=False, help="If set, only evaluate RQE vs PPO. Otherwise also run RQE vs RQE and PPO vs PPO matrices.")
    parser.add_argument("--use_recurrent_rqe", "--use_recurrent_a", dest="use_recurrent_a", action="store_true", default=False, help="Actors in RQE group use RNN")
    parser.add_argument("--use_recurrent_ppo", "--use_recurrent_b", dest="use_recurrent_b", action="store_true", default=False, help="Actors in PPO group use RNN")
    parser.add_argument("--heatmap_path", type=str, default="hanabi_heatmap.png", help="Output heatmap path")
    parser.add_argument("--deterministic_eval", action="store_true", default=False, help="Use greedy actions")
    parser.add_argument("--hanabi_name", type=str, default="Hanabi-Full", help="Which Hanabi env to run")
    parser.add_argument("--num_agents", type=int, default=2, help="Number of players (expect 2)")
    parser.add_argument("--varepsilon", type=float, default=0.0, help="Epsilon for random legal action override")
    args = parser.parse_args()

    # Force 2-agent decentralised setup
    args.env_name = "Hanabi"
    args.use_centralized_V = False
    args.share_policy = False
    args.n_eval_rollout_threads = 1
    two_side_mode = any([
        args.actor_paths_a_risk,
        args.actor_paths_a_ippo,
        args.actor_paths_b_risk,
        args.actor_paths_b_ippo,
    ])
    if two_side_mode:
        required_two_side = [
            args.actor_paths_a_risk,
            args.actor_paths_a_ippo,
            args.actor_paths_b_risk,
            args.actor_paths_b_ippo,
        ]
        if not all(required_two_side):
            raise ValueError("When using agent-specific risk/IPPO inputs, all of actor_paths_a_risk, actor_paths_a_ippo, actor_paths_b_risk, actor_paths_b_ippo must be set.")
    else:
        actor_list_a = parse_paths(args.actor_paths_rqe)
        actor_list_b = parse_paths(args.actor_paths_ppo)
        if len(actor_list_a) == 0 or len(actor_list_b) == 0:
            raise ValueError("actor_paths_rqe and actor_paths_ppo must contain at least one path each.")

    device = torch.device("cuda:0" if args.cuda and torch.cuda.is_available() else "cpu")
    envs = make_env(args)

    if two_side_mode:
        paths_a_risk = parse_paths(args.actor_paths_a_risk)
        paths_a_ippo = parse_paths(args.actor_paths_a_ippo)
        paths_b_risk = parse_paths(args.actor_paths_b_risk)
        paths_b_ippo = parse_paths(args.actor_paths_b_ippo)
        if min(len(paths_a_risk), len(paths_a_ippo), len(paths_b_risk), len(paths_b_ippo)) == 0:
            raise ValueError("Each of agent A risk/IPPO and agent B risk/IPPO path lists must contain at least one path.")

        actors_a = []
        labels_a = []
        for idx, p in enumerate(paths_a_risk):
            actors_a.append(load_actor(args, envs, p, device, args.use_recurrent_a))
            labels_a.append("RQE")
        for idx, p in enumerate(paths_a_ippo):
            actors_a.append(load_actor(args, envs, p, device, args.use_recurrent_a))
            labels_a.append("PPO")

        actors_b = []
        labels_b = []
        for idx, p in enumerate(paths_b_risk):
            actors_b.append(load_actor(args, envs, p, device, args.use_recurrent_b))
            labels_b.append("RQE")
        for idx, p in enumerate(paths_b_ippo):
            actors_b.append(load_actor(args, envs, p, device, args.use_recurrent_b))
            labels_b.append("PPO")

        matrix_cross = np.zeros((len(actors_a), len(actors_b)), dtype=np.float32)
        for i, act_a in enumerate(actors_a):
            for j, act_b in enumerate(actors_b):
                res = eval_pair(args, envs, act_a, act_b, device)
                matrix_cross[i, j] = res[0]
                print(f"{labels_a[i]} (agent1) vs {labels_b[j]} (agent2): agent1={res[0]:.3f}, agent2={res[1]:.3f}")

        # plot_heatmap(matrix_cross,
        #              labels_a,
        #              labels_b,
        #              args.heatmap_path,
        #              xlabel="AgentB",
        #              ylabel="AgentA")
        plot_heatmap(matrix_cross,
                     labels_a,
                     labels_b,
                     args.heatmap_path,
                     xlabel="",
                     ylabel="")
    else:
        actors_a = [load_actor(args, envs, p, device, args.use_recurrent_a) for p in actor_list_a]
        actors_b = [load_actor(args, envs, p, device, args.use_recurrent_b) for p in actor_list_b]

        # Build combined list: first all RQE actors, then all PPO actors
        actors_all = actors_a + actors_b
        labels_all = [f"RQE{i + 1}" for i in range(len(actor_list_a))] + [f"PPO{j + 1}" for j in range(len(actor_list_b))]
        matrix_all = np.zeros((len(actors_all), len(actors_all)), dtype=np.float32)

        for i, act0 in enumerate(actors_all):
            for j, act1 in enumerate(actors_all):
                res = eval_pair(args, envs, act0, act1, device)
                matrix_all[i, j] = res[0]  # agent1 avg reward (index 0)
                print(f"{labels_all[i]} (agent1) vs {labels_all[j]} (agent2): agent1={res[0]:.3f}, agent2={res[1]:.3f}")

        plot_heatmap(matrix_all,
                     labels_all,
                     labels_all,
                     args.heatmap_path,
                     xlabel="Agent2",
                     ylabel="Agent1")

    envs.close()


if __name__ == "__main__":
    main()
