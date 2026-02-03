#!/usr/bin/env python
"""
Evaluate saved Hanabi policies in cross-play and render a block-labeled heatmap
that matches the provided reference figure (PPO/RQE groups split with labels).

Example (mirrors draw.slurm):
python -m unified.runner.hanabi.eval.cross_play_plot \
  --actor_paths_a_risk "/path/to/risk/1.pt,/path/to/risk/2.pt" \
  --actor_paths_a_ippo "/path/to/ippo/1.pt,/path/to/ippo/2.pt" \
  --actor_paths_b_risk "/path/to/risk/1.pt,/path/to/risk/2.pt" \
  --actor_paths_b_ippo "/path/to/ippo/1.pt,/path/to/ippo/2.pt" \
  --hanabi_name Hanabi-Full-Minimal \
  --eval_episodes 25 --episode_length 50 \
  --heatmap_path logs/hanabi_cross_play.png
"""

import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import pickle
from pathlib import Path

from unified.runner.hanabi.config import get_config
from unified.runner.hanabi.eval.eval_hanabi_matrix import (
    _group_boundaries,
    _group_centers,
    eval_pair,
    load_actor,
    make_env,
    parse_paths,
)


def _build_group(paths_ippo, paths_risk, args, envs, device, use_recurrent, ppo_first=True):
    """Load actors into a single list with PPO first (matching the reference figure)."""
    actors = []
    labels = []
    ordered = [("PPO", paths_ippo), ("RQE", paths_risk)] if ppo_first else [("RQE", paths_risk), ("PPO", paths_ippo)]
    for label, path_list in ordered:
        for p in path_list:
            actors.append(load_actor(args, envs, p, device, use_recurrent))
            labels.append(label)
    return actors, labels


def _evaluate_matrix(args, envs, device, ppo_first=True):
    paths_a_risk = parse_paths(args.actor_paths_a_risk)
    paths_a_ippo = parse_paths(args.actor_paths_a_ippo)
    paths_b_risk = parse_paths(args.actor_paths_b_risk)
    paths_b_ippo = parse_paths(args.actor_paths_b_ippo)

    if min(len(paths_a_risk), len(paths_a_ippo), len(paths_b_risk), len(paths_b_ippo)) == 0:
        raise ValueError("Each of actor_paths_a_risk, actor_paths_a_ippo, actor_paths_b_risk, actor_paths_b_ippo must contain at least one path.")

    actors_a, labels_a = _build_group(paths_ippo=paths_a_ippo,
                                      paths_risk=paths_a_risk,
                                      args=args,
                                      envs=envs,
                                      device=device,
                                      use_recurrent=args.use_recurrent_a,
                                      ppo_first=ppo_first)
    actors_b, labels_b = _build_group(paths_ippo=paths_b_ippo,
                                      paths_risk=paths_b_risk,
                                      args=args,
                                      envs=envs,
                                      device=device,
                                      use_recurrent=args.use_recurrent_b,
                                      ppo_first=ppo_first)

    matrix = np.zeros((len(actors_a), len(actors_b)), dtype=np.float32)
    for i, act_a in enumerate(actors_a):
        for j, act_b in enumerate(actors_b):
            res = eval_pair(args, envs, act_a, act_b, device)
            matrix[i, j] = res[0]
            print(f"{labels_a[i]} (agent1) vs {labels_b[j]} (agent2): agent1={res[0]:.3f}, agent2={res[1]:.3f}")

    return matrix, labels_a, labels_b


def plot_cross_play_heatmap(matrix, labels_a, labels_b, outfile):
    fig, ax = plt.subplots(figsize=(10, 10))

    vmin, vmax = float(np.min(matrix)), float(np.max(matrix))
    im = ax.imshow(
        matrix,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        origin="upper",  # first row (PPO) at top
        aspect="equal",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.035)
    cbar.ax.tick_params(labelsize=10)

    xb, prefixes_b = _group_boundaries(labels_b)
    yb, prefixes_a = _group_boundaries(labels_a)
    for pos in xb:
        ax.axvline(x=pos - 0.5, color="black", linewidth=1.2)
    for pos in yb:
        ax.axhline(y=pos - 0.5, color="black", linewidth=1.2)

    border = plt.Rectangle((-0.5, -0.5),
                           width=matrix.shape[1],
                           height=matrix.shape[0],
                           fill=False,
                           edgecolor="black",
                           linewidth=2.0)
    ax.add_patch(border)

    centers_x = _group_centers(xb)
    centers_y = _group_centers(yb)

    ax.set_xticks(centers_x)
    ax.set_yticks(centers_y)
    ax.set_xticklabels([f"{p}\nAgent 1" for p in prefixes_b], fontsize=11)
    ax.set_yticklabels([f"{p}\nAgent 2" for p in prefixes_a], fontsize=11, va="center")
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

    ax.set_xlim(-0.5, matrix.shape[1] - 0.5)
    # Keep first row (PPO) at the top so diagonal runs from top-left to bottom-right.
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)

    fig.tight_layout()
    plt.savefig(outfile, dpi=200)
    print(f"Saved cross-play heatmap to {outfile}")


def save_matrix_pickle(matrix, outfile):
    """Save cross-play matrix to a pickle alongside the heatmap."""
    pkl_path = Path(outfile).with_suffix(".pkl")
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cross_play": matrix}
    with pkl_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved cross-play pickle to {pkl_path}")


def build_parser():
    parser = get_config()
    parser.add_argument("--actor_paths_a_risk", type=str, required=True, help="Comma-separated list or txt file of Agent A risk-averse actor paths (agent1)")
    parser.add_argument("--actor_paths_a_ippo", type=str, required=True, help="Comma-separated list or txt file of Agent A IPPO actor paths (agent1)")
    parser.add_argument("--actor_paths_b_risk", type=str, required=True, help="Comma-separated list or txt file of Agent B risk-averse actor paths (agent2)")
    parser.add_argument("--actor_paths_b_ippo", type=str, required=True, help="Comma-separated list or txt file of Agent B IPPO actor paths (agent2)")
    parser.add_argument("--heatmap_path", type=str, default="logs/hanabi_cross_play.png", help="Output heatmap path")
    parser.add_argument("--deterministic_eval", action="store_true", default=False, help="Use greedy actions")
    parser.add_argument("--use_recurrent_a", action="store_true", default=False, help="Actors in Agent A group use RNN")
    parser.add_argument("--use_recurrent_b", action="store_true", default=False, help="Actors in Agent B group use RNN")
    parser.add_argument("--hanabi_name", type=str, default="Hanabi-Full", help="Which Hanabi env to run")
    parser.add_argument("--num_agents", type=int, default=2, help="Number of players (expect 2)")
    parser.add_argument("--varepsilon", type=float, default=0.0, help="Epsilon for random legal action override")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    args.env_name = "Hanabi"
    args.use_centralized_V = False
    args.share_policy = False
    args.n_eval_rollout_threads = 1

    device = torch.device("cuda:0" if args.cuda and torch.cuda.is_available() else "cpu")
    envs = make_env(args)

    # Enforce PPO-first ordering on both axes to match reference layout.
    matrix, labels_a, labels_b = _evaluate_matrix(args, envs, device, ppo_first=True)
    plot_cross_play_heatmap(matrix, labels_a, labels_b, args.heatmap_path)
    save_matrix_pickle(matrix, args.heatmap_path)

    envs.close()


if __name__ == "__main__":
    main()
