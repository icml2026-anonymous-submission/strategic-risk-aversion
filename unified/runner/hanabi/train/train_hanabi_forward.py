#!/usr/bin/env python
import sys
import os
import wandb
import socket
import setproctitle
import copy
import json
import numpy as np
from pathlib import Path
import torch
from unified.runner.hanabi.config import get_config
from unified.envs.hanabi.Hanabi_Env import HanabiEnv
from unified.envs.hanabi.env_wrappers import ChooseSubprocVecEnv, ChooseDummyVecEnv

"""Train script for Hanabi."""

def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Hanabi":
                assert all_args.num_agents > 1 and all_args.num_agents < 6, (
                    "num_agents can be only between 2-5.")
                env = HanabiEnv(all_args, (all_args.seed + rank * 1000))
            else:
                print("Can not support the " +
                      all_args.env_name + "environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 1000)
            return env

        return init_env

    if all_args.n_rollout_threads == 1:
        return ChooseDummyVecEnv([get_env_fn(0)])
    else:
        return ChooseSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "Hanabi":
                assert all_args.num_agents > 1 and all_args.num_agents < 6, (
                    "num_agents can be only between 2-5.")
                env = HanabiEnv(
                    all_args, (all_args.seed * 50000 + rank * 10000))
            else:
                print("Can not support the " +
                      all_args.env_name + "environment.")
                raise NotImplementedError
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env

        return init_env

    if all_args.n_eval_rollout_threads == 1:
        return ChooseDummyVecEnv([get_env_fn(0)])
    else:
        return ChooseSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def parse_args(args, parser):
    parser.add_argument('--hanabi_name', type=str,
                        default='Hanabi-Very-Small', help="Which env to run on")
    parser.add_argument('--num_agents', type=int,
                        default=2, help="number of players")
    parser.add_argument('--dual_risk_envs', action='store_true', default=False,
                        help="Train two separate risk_averse_ippo envs: player0+adv0 and player1+adv1 simultaneously.")
    # parser.add_argument('--share_4p_pairs', action='store_true', default=False,
    #                     help="If num_agents==4 and algorithm=risk_averse_ippo, share policy between players 0/2 (primary) and 1/3 (adversary).")
    parser.add_argument('--print_roles_only', action='store_true', default=False,
                        help="Debug: print computed primary/adversary roles and shared policy map, then exit.")

    all_args = parser.parse_known_args(args)[0]

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.algorithm_name == "rmappo":
        print("u are choosing to use rmappo, we set use_recurrent_policy to be True")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name == "mappo":
        print("u are choosing to use mappo, we set use_recurrent_policy & use_naive_recurrent_policy to be False")
        all_args.use_recurrent_policy = False 
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name in ["ippo", "risk_averse_ippo"]:
        print("u are choosing to use ippo-style, we set use_centralized_V to be False and disable RNN")
        all_args.use_centralized_V = False
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        # IPPO and risk_averse_ippo should train independent policies (no sharing).
        all_args.share_policy = True
    else:
        raise NotImplementedError

    # # Optional 4-player pairing for risk_averse_ippo.
    # if (
    #     all_args.algorithm_name == "risk_averse_ippo"
    #     and all_args.num_agents == 4
    #     and all_args.share_4p_pairs
    # ):
    #     all_args.shared_policy_map = {0: 0, 1: 1, 2: 0, 3: 1}
    #     all_args.adversary_ids = [1, 3]
    #     all_args.reference_ids = [0, 2]
    #     print("risk_averse_ippo 4-player pairing enabled: primaries [0,2] share policy; adversaries [1,3] share policy")

    # # Debug printing for role configuration without launching training.
    # if all_args.print_roles_only:
    #     shared_map = getattr(all_args, "shared_policy_map", None)
    #     if shared_map is None:
    #         shared_map = {aid: aid for aid in range(all_args.num_agents)}
    #     reference_ids = getattr(all_args, "reference_ids", [getattr(all_args, "reference_id", 0)])
    #     adversary_ids = getattr(all_args, "adversary_ids", [getattr(all_args, "adversary_id", 1)])
    #     print(f"[roles] num_agents={all_args.num_agents}")
    #     print(f"[roles] shared_policy_map={shared_map}")
    #     print(f"[roles] reference_ids={reference_ids}")
    #     print(f"[roles] adversary_ids={adversary_ids}")
    #     sys.exit(0)
    # cuda
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    # run dir
    run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[
                       0] + "/results") / all_args.env_name / all_args.hanabi_name / all_args.algorithm_name / all_args.experiment_name
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    if all_args.use_wandb and not all_args.dual_risk_envs:
        run = wandb.init(config=all_args,
                         project=all_args.env_name,
                         entity=all_args.user_name,
                         notes=socket.gethostname(),
                         name=str(all_args.algorithm_name) + "_" +
                             str(all_args.experiment_name) +
                              "_seed" + str(all_args.seed),
                         group=all_args.hanabi_name,
                         dir=str(run_dir),
                         job_type="training",
                         reinit=True)
    else:
        if not run_dir.exists():
            curr_run = 'run1'
        else:
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if
                             str(folder.name).startswith('run')]
            if len(exst_run_nums) == 0:
                curr_run = 'run1'
            else:
                curr_run = 'run%i' % (max(exst_run_nums) + 1)
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))

    if all_args.dual_risk_envs and all_args.algorithm_name == "risk_averse_ippo":
        # Train player0+adv0 and player1+adv1 in two independent envs.
        if all_args.use_wandb:
            print("dual_risk_envs currently disables wandb to keep two runs lightweight.")
        all_args.use_wandb = False
        setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + str(
            all_args.env_name) + "-" + str(all_args.experiment_name) + "-dual" + "@" + str(all_args.user_name))
        shared_save_dir = run_dir / "models"
        if not shared_save_dir.exists():
            os.makedirs(shared_save_dir)

        def build_policy_from_actor(path, envs, args):
            from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy
            if not os.path.exists(path):
                return None
            tmp_args = copy.deepcopy(args)
            tmp_args.use_recurrent_policy = args.use_recurrent_policy
            share_observation_space = envs.share_observation_space[0] if tmp_args.use_centralized_V else envs.observation_space[0]
            pol = Policy(tmp_args,
                         envs.observation_space[0],
                         share_observation_space,
                         envs.action_space[0],
                         device=device)
            pol.actor.load_state_dict(torch.load(path, map_location=device))
            pol.actor.eval()
            return pol

        def clone_policy_from_runner(runner):
            """Create a lightweight, eval-mode copy of the runner's primary policy for adversary KL."""
            from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy
            args = runner.all_args
            envs = runner.envs
            share_observation_space = envs.share_observation_space[0] if args.use_centralized_V else envs.observation_space[0]
            pol = Policy(args,
                         envs.observation_space[0],
                         share_observation_space,
                         envs.action_space[0],
                         device=device)
            pol.actor.load_state_dict(copy.deepcopy(runner.trainer[getattr(runner, "reference_id", 0)].policy.actor.state_dict()))
            pol.actor.eval()
            return pol

        def build_runner(player_slot: int):
            player_args = copy.deepcopy(all_args)
            player_args.seed = all_args.seed + player_slot * 100
            player_args.experiment_name = f"{all_args.experiment_name}_p{player_slot}"
            player_args.save_adversary = False
            player_args.risk_player_slot = player_slot
            player_args.export_save_dir = str(shared_save_dir)
            player_args.model_dir = str(shared_save_dir)
            # Avoid doubling memory when both runners live at once: split rollout/train threads.
            player_args.n_rollout_threads = max(1, all_args.n_rollout_threads // 2)
            player_args.n_training_threads = max(1, all_args.n_training_threads // 2)
            player_run_dir = run_dir / f"player{player_slot}"
            if not player_run_dir.exists():
                os.makedirs(player_run_dir)

            torch.manual_seed(player_args.seed)
            torch.cuda.manual_seed_all(player_args.seed)
            np.random.seed(player_args.seed)

            envs_p = make_train_env(player_args)
            eval_envs_p = make_eval_env(player_args) if player_args.use_eval else None
            config_p = {
                "all_args": player_args,
                "envs": envs_p,
                "eval_envs": eval_envs_p,
                "num_agents": player_args.num_agents,
                "device": device,
                "run_dir": player_run_dir
            }
            if player_args.share_policy:
                from unified.runner.hanabi.shared.hanabi_runner_forward import HanabiRunner as Runner
            else:
                from unified.runner.hanabi.separated.hanabi_runner_forward import HanabiRunner as Runner
            return Runner(config_p)

        runner_p0 = build_runner(0)
        runner_p1 = build_runner(1)

        # Run two players in interleaved chunks using persistent runners.
        episodes_total = int(all_args.num_env_steps) // all_args.episode_length // all_args.n_rollout_threads
        chunk_eps = max(1, all_args.save_interval)
        latest_p0_policy = None
        latest_p1_policy = None

        while runner_p0.episodes_done < episodes_total or runner_p1.episodes_done < episodes_total:
            if runner_p0.episodes_done < episodes_total:
                if latest_p1_policy is not None and hasattr(runner_p0, "external_ref_policy"):
                    runner_p0.external_ref_policy = latest_p1_policy
                runner_p0.max_episodes_override = chunk_eps
                runner_p0.run()
                latest_p0_policy = clone_policy_from_runner(runner_p0)

            if runner_p1.episodes_done < episodes_total:
                if latest_p0_policy is not None and hasattr(runner_p1, "external_ref_policy"):
                    runner_p1.external_ref_policy = latest_p0_policy
                runner_p1.max_episodes_override = chunk_eps
                runner_p1.run()
                latest_p1_policy = clone_policy_from_runner(runner_p1)

        # Cleanup and export summaries once after full dual training.
        for slot, runner_obj in enumerate([runner_p0, runner_p1]):
            try:
                def _json_safe(x):
                    if hasattr(x, "item"):
                        return x.item()
                    if isinstance(x, (np.generic,)):
                        return x.tolist()
                    if isinstance(x, (np.ndarray,)):
                        return x.tolist()
                    return x
                with open(str(runner_obj.log_dir + '/summary.json'), "w") as f:
                    json.dump(runner_obj.writter.scalar_dict, f, default=_json_safe)
            except Exception as e:
                print(f"skip exporting scalars for player{slot} due to: {e}")
            runner_obj.writter.close()
            runner_obj.envs.close()
            if runner_obj.use_eval and runner_obj.eval_envs is not runner_obj.envs:
                runner_obj.eval_envs.close()

        print(f"Dual risk-averse training finished. Player policies saved to {shared_save_dir}.")
        return

    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + str(
        all_args.env_name) + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name))

    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    num_agents = all_args.num_agents

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }

    # run experiments
    if all_args.share_policy:
        from unified.runner.hanabi.shared.hanabi_runner_forward import HanabiRunner as Runner
    else:
        from unified.runner.hanabi.separated.hanabi_runner_forward import HanabiRunner as Runner

    runner = Runner(config)
    runner.run()

    # post process
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])