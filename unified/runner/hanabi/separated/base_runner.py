
import time
import wandb
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter

from unified.utils.hanabi.separated_buffer import SeparatedReplayBuffer
from unified.utils.hanabi.util import update_linear_schedule

def _t2n(x):
    return x.detach().cpu().numpy()

class Runner(object):
    def __init__(self, config):

        self.all_args = config['all_args']
        self.envs = config['envs']
        self.eval_envs = config['eval_envs']
        self.device = config['device']
        self.num_agents = config['num_agents']

        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_wandb = self.all_args.use_wandb
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N

        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # dir
        self.model_dir = self.all_args.model_dir
        if self.all_args.algorithm_name == "risk_averse_ippo":
            # Primary/adversary setup: agent 0 is primary by default, agent 1 adversary.
            self.reference_id = getattr(self.all_args, "reference_id", 0)
            self.adversary_id = getattr(self.all_args, "adversary_id", 1)
            # Optional lists for multi-seat sharing (e.g., 4-player pairing).
            # self.reference_ids = getattr(self.all_args, "reference_ids", [self.reference_id])
            # self.adversary_ids = getattr(self.all_args, "adversary_ids", [self.adversary_id])
            # self.adversary_id_set = set(self.adversary_ids)
            # self.save_adversary = getattr(self.all_args, "save_adversary", True)
            # Optional external reference policy (used when coupling multiple risk-averse players).
            self.external_ref_policy = None
            # Optional export settings when running multiple risk-averse environments.
            self.risk_player_slot = getattr(self.all_args, "risk_player_slot", None)
            self.export_save_dir = getattr(self.all_args, "export_save_dir", None)
            # Allow capping episodes for interleaved dual training.
            self.max_episodes_override = getattr(self.all_args, "max_episodes_override", None)

        if self.use_render:
            import imageio
            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / 'gifs')
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            if self.use_wandb:
                self.save_dir = str(wandb.run.dir)
            else:
                self.run_dir = config["run_dir"]
                self.log_dir = str(self.run_dir / 'logs')
                if not os.path.exists(self.log_dir):
                    os.makedirs(self.log_dir)
                self.writter = SummaryWriter(self.log_dir)
                self.save_dir = str(self.run_dir / 'models')
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)


        if self.all_args.algorithm_name == "risk_averse_ippo":
            from unified.algorithms.hanabi.srpo.risk_averse_ippo import RiskAverseIPPO as TrainAlgo
            from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy
        else:
            from unified.algorithms.hanabi.ippo.ippo import IPPO as TrainAlgo
            from unified.algorithms.hanabi.ippo.algorithm.ippo_policy import IPPOPolicy as Policy


        print("share_observation_space: ", self.envs.share_observation_space)
        print("observation_space: ", self.envs.observation_space)
        print("action_space: ", self.envs.action_space)

        # Shared policy mapping support (e.g., share policy 0 with agent 2, policy 1 with agent 3).
        shared_map = getattr(self.all_args, "shared_policy_map", None)
        if shared_map is None:
            shared_map = {aid: aid for aid in range(self.num_agents)}
        self.policy_leader = {aid: shared_map.get(aid, aid) for aid in range(self.num_agents)}

        self.policy = [None] * self.num_agents
        self.trainer = [None] * self.num_agents
        self.buffer = []

        for agent_id in range(self.num_agents):
            leader = self.policy_leader.get(agent_id, agent_id)
            if self.policy[leader] is None:
                share_observation_space = self.envs.share_observation_space[agent_id] if self.use_centralized_V else self.envs.observation_space[agent_id]
                po = Policy(self.all_args,
                            self.envs.observation_space[agent_id],
                            share_observation_space,
                            self.envs.action_space[agent_id],
                            device = self.device)
                tr = TrainAlgo(self.all_args, po, device = self.device)
                self.policy[leader] = po
                self.trainer[leader] = tr

            self.policy[agent_id] = self.policy[leader]
            self.trainer[agent_id] = self.trainer[leader]

            share_observation_space = self.envs.share_observation_space[agent_id] if self.use_centralized_V else self.envs.observation_space[agent_id]
            bu = SeparatedReplayBuffer(self.all_args,
                                       self.envs.observation_space[agent_id],
                                       share_observation_space,
                                       self.envs.action_space[agent_id])
            self.buffer.append(bu)

        if self.model_dir is not None:
            self.restore()
            
    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError
    
    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            next_value = self.trainer[agent_id].policy.get_values(self.buffer[agent_id].share_obs[-1], 
                                                                self.buffer[agent_id].rnn_states_critic[-1],
                                                                self.buffer[agent_id].masks[-1])
            next_value = _t2n(next_value)
            if self.algorithm_name == "risk_averse_ippo" and agent_id == getattr(self, "adversary_id", -1):
                # adversary uses negated rewards to minimize primary agent returns
                self.buffer[agent_id].rewards = -self.buffer[agent_id].rewards
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        # random update order

        action_dim=self.buffer[0].actions.shape[-1]
        factor = np.ones((self.episode_length, self.n_rollout_threads, 1), dtype=np.float32)

        for agent_id in torch.randperm(self.num_agents):
            self.trainer[agent_id].prep_training()
            self.buffer[agent_id].update_factor(factor)
            available_actions = None if self.buffer[agent_id].available_actions is None \
                else self.buffer[agent_id].available_actions[:-1].reshape(-1, *self.buffer[agent_id].available_actions.shape[2:])
            
            old_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                                                        self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                                                        self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                                                        self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                                                        available_actions,
                                                        self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))
            ref_policy = None
            is_adversary = False
            if self.algorithm_name == "risk_averse_ippo":
                # is_adversary = (agent_id == getattr(self, "adversary_id", -1))
                is_adversary = (agent_id == getattr(self, "adversary_id", -1))
                if is_adversary:
                    ref_policy = getattr(self, "external_ref_policy", None)
                    if ref_policy is None:
                        ref_policy = self.trainer[getattr(self, "reference_id", 0)].policy
                    # Ensure actor parameters live on the training device.
                    if hasattr(ref_policy, "actor"):
                        ref_policy.actor.to(self.device)
                train_info = self.trainer[agent_id].train(
                    self.buffer[agent_id],
                    ref_policy=ref_policy,
                    is_adversary=is_adversary,
                )
            else:
                # Standard algorithms expect only the buffer argument.
                train_info = self.trainer[agent_id].train(self.buffer[agent_id])

            new_actions_logprob, _ =self.trainer[agent_id].policy.actor.evaluate_actions(self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                                                        self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                                                        self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                                                        self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                                                        available_actions,
                                                        self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:]))

            factor = factor*_t2n(torch.prod(torch.exp(new_actions_logprob-old_actions_logprob),dim=-1).reshape(self.episode_length,self.n_rollout_threads,1))
            train_infos.append(train_info)      
            self.buffer[agent_id].after_update()

        return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            policy_actor = self.trainer[agent_id].policy.actor
            torch.save(policy_actor.state_dict(), str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt")
            policy_critic = self.trainer[agent_id].policy.critic
            torch.save(policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + str(agent_id) + ".pt")
            if self.trainer[agent_id]._use_valuenorm:
                policy_vnrom = self.trainer[agent_id].value_normalizer
                torch.save(policy_vnrom.state_dict(), str(self.save_dir) + "/vnrom_agent" + str(agent_id) + ".pt")
            # if (
            #     self.algorithm_name == "risk_averse_ippo"
            #     and agent_id in getattr(self, "reference_ids", [getattr(self, "reference_id", -1)])
            #     and getattr(self, "risk_player_slot", None) is not None
            #     and getattr(self, "export_save_dir", None) is not None
            # ):
            #     # Also export the reference agent under the global player slot path.
            #     os.makedirs(self.export_save_dir, exist_ok=True)
            #     slot = getattr(self, "risk_player_slot")
            #     torch.save(policy_actor.state_dict(), os.path.join(self.export_save_dir, f"actor_agent{slot}.pt"))
            #     torch.save(policy_critic.state_dict(), os.path.join(self.export_save_dir, f"critic_agent{slot}.pt"))
            #     if self.trainer[agent_id]._use_valuenorm:
            #         torch.save(
            #             self.trainer[agent_id].value_normalizer.state_dict(),
            #             os.path.join(self.export_save_dir, f"vnrom_agent{slot}.pt"),
            #         )

    def restore(self):
        for agent_id in range(self.num_agents):
            actor_path = str(self.model_dir) + '/actor_agent' + str(agent_id) + '.pt'
            critic_path = str(self.model_dir) + '/critic_agent' + str(agent_id) + '.pt'
            vn_path = str(self.model_dir) + '/vnrom_agent' + str(agent_id) + '.pt'
            if not os.path.exists(actor_path) or not os.path.exists(critic_path):
                continue
            # if (
            #     self.all_args.algorithm_name == "risk_averse_ippo"
            #     and not getattr(self, "save_adversary", True)
            #     and agent_id in getattr(self, "adversary_id_set", {getattr(self, "adversary_id", -1)})
            #     and not os.path.exists(actor_path)
            # ):
            #     # Skip missing adversary checkpoints when adversary saving is disabled.
            #     continue
            policy_actor_state_dict = torch.load(actor_path)
            self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)
            policy_critic_state_dict = torch.load(critic_path)
            self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)
            if self.trainer[agent_id]._use_valuenorm and os.path.exists(vn_path):
                policy_vnrom_state_dict = torch.load(vn_path)
                self.trainer[agent_id].value_normalizer.load_state_dict(policy_vnrom_state_dict)

    def log_train(self, train_infos, total_num_steps): 
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                if self.use_wandb:
                    wandb.log({agent_k: v}, step=total_num_steps)
                else:
                    self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) > 0:
                if self.use_wandb:
                    wandb.log({k: np.mean(v)}, step=total_num_steps)
                else:
                    self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)
