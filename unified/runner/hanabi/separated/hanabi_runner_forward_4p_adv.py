import numpy as np
import torch

from unified.runner.hanabi.separated.hanabi_runner_forward import HanabiRunner as BaseHanabiRunner


def _t2n(x):
    return x.detach().cpu().numpy()


class HanabiRunner4PAdv(BaseHanabiRunner):
    """Separated-policy runner for 4-player Hanabi with shared adversary policy."""

    def __init__(self, config):
        # Enforce 4-player setup and preset shared mapping before base init.
        all_args = config["all_args"]
        if getattr(all_args, "num_agents", None) != 4:
            raise ValueError("HanabiRunner4PAdv expects num_agents==4")

        # Share a single adversary policy across players 1/2/3.
        if getattr(all_args, "shared_policy_map", None) is None:
            all_args.shared_policy_map = {0: 0, 1: 1, 2: 1, 3: 1}

        # Primary/adversary bookkeeping for risk_averse_ippo.
        all_args.reference_id = getattr(all_args, "reference_id", 0)
        all_args.adversary_id = getattr(all_args, "adversary_id", 1)
        self.adversary_ids = [1, 2, 3]

        super().__init__(config)

    @torch.no_grad()
    def collect(self, step):
        # Randomize which agent acts first each environment step.
        for current_agent_id in np.random.permutation(self.num_agents):
            env_actions = np.ones((self.n_rollout_threads, *self.turn_actions.shape[2:]), dtype=np.float32) * (-1.0)
            choose = np.any(self.use_available_actions == 1, axis=1)
            if ~np.any(choose):
                self.reset_choose = np.ones(self.n_rollout_threads) == 1.0
                break

            self.trainer[current_agent_id].prep_rollout()
            agent_share_obs = self._slice_agent(self.use_share_obs[choose], current_agent_id)
            agent_obs = self._slice_agent(self.use_obs[choose], current_agent_id)
            agent_avail = self._slice_agent(self.use_available_actions[choose], current_agent_id) if self.use_available_actions is not None else None

            value, action, action_log_prob, rnn_state, rnn_state_critic = \
                self.trainer[current_agent_id].policy.get_actions(
                    agent_share_obs,
                    agent_obs,
                    self.turn_rnn_states[choose, current_agent_id],
                    self.turn_rnn_states_critic[choose, current_agent_id],
                    self.turn_masks[choose, current_agent_id],
                    agent_avail,
                )

            self.turn_obs[choose, current_agent_id] = agent_obs.copy()
            self.turn_share_obs[choose, current_agent_id] = agent_share_obs.copy()
            if self.turn_available_actions is not None:
                self.turn_available_actions[choose, current_agent_id] = agent_avail.copy()
            self.turn_values[choose, current_agent_id] = _t2n(value)
            self.turn_actions[choose, current_agent_id] = _t2n(action)
            env_actions[choose] = _t2n(action)
            self.turn_action_log_probs[choose, current_agent_id] = _t2n(action_log_prob)
            self.turn_rnn_states[choose, current_agent_id] = _t2n(rnn_state)
            self.turn_rnn_states_critic[choose, current_agent_id] = _t2n(rnn_state_critic)

            obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(env_actions)

            self.true_total_num_steps += (choose == True).sum()
            share_obs = share_obs if self.use_centralized_V else obs

            self.use_obs = obs.copy()
            self.use_share_obs = share_obs.copy()
            self.use_available_actions = available_actions.copy()

            self.turn_rewards[choose, current_agent_id] = self.turn_rewards_since_last_action[choose, current_agent_id].copy()
            self.turn_rewards_since_last_action[choose, current_agent_id] = 0.0
            self.turn_rewards_since_last_action[choose] += rewards[choose]

            self.reset_choose[dones == True] = np.ones((dones == True).sum(), dtype=bool)
            if self.turn_available_actions is not None:
                self.use_available_actions[dones == True] = np.zeros(((dones == True).sum(), *self.turn_available_actions.shape[2:]), dtype=np.float32)
            self.turn_masks[dones == True] = np.zeros(((dones == True).sum(), self.num_agents, 1), dtype=np.float32)
            self.turn_rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            self.turn_rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), self.num_agents, *self.turn_rnn_states_critic.shape[2:]), dtype=np.float32)

            left_agent_id = current_agent_id + 1
            left_agents_num = self.num_agents - left_agent_id
            if left_agents_num > 0:
                self.turn_active_masks[dones == True, left_agent_id:] = np.zeros(((dones == True).sum(), left_agents_num, 1), dtype=np.float32)
                self.turn_rewards[dones == True, left_agent_id:] = self.turn_rewards_since_last_action[dones == True, left_agent_id:]
                self.turn_rewards_since_last_action[dones == True, left_agent_id:] = np.zeros(((dones == True).sum(), left_agents_num, 1), dtype=np.float32)
                self.turn_values[dones == True, left_agent_id:] = np.zeros(((dones == True).sum(), left_agents_num, 1), dtype=np.float32)
                self.turn_obs[dones == True, left_agent_id:] = 0
                self.turn_share_obs[dones == True, left_agent_id:] = 0

            self.turn_masks[dones == False, current_agent_id] = np.ones(((dones == False).sum(), 1), dtype=np.float32)
            self.turn_active_masks[dones == False, current_agent_id] = np.ones(((dones == False).sum(), 1), dtype=np.float32)

            for done, info in zip(dones, infos):
                if done and 'score' in info.keys():
                    self.scores.append(info['score'])

    @torch.no_grad()
    def compute(self):
        # Negate rewards for all adversarial seats, not just the lead adversary_id.
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            next_value = self.trainer[agent_id].policy.get_values(
                self.buffer[agent_id].share_obs[-1],
                self.buffer[agent_id].rnn_states_critic[-1],
                self.buffer[agent_id].masks[-1]
            )
            next_value = _t2n(next_value)
            if self.algorithm_name == "risk_averse_ippo" and agent_id in self.adversary_ids:
                self.buffer[agent_id].rewards = -self.buffer[agent_id].rewards
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        action_dim = self.buffer[0].actions.shape[-1]
        factor = np.ones((self.episode_length, self.n_rollout_threads, 1), dtype=np.float32)

        for agent_id in torch.randperm(self.num_agents):
            self.trainer[agent_id].prep_training()
            self.buffer[agent_id].update_factor(factor)
            available_actions = None if self.buffer[agent_id].available_actions is None \
                else self.buffer[agent_id].available_actions[:-1].reshape(-1, *self.buffer[agent_id].available_actions.shape[2:])

            old_actions_logprob, _ = self.trainer[agent_id].policy.actor.evaluate_actions(
                self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                available_actions,
                self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:])
            )

            ref_policy = None
            is_adversary = (agent_id in getattr(self, "adversary_ids", []))
            if self.algorithm_name == "risk_averse_ippo" and is_adversary:
                ref_policy = getattr(self, "external_ref_policy", None)
                if ref_policy is None:
                    ref_policy = self.trainer[getattr(self, "reference_id", 0)].policy
                if hasattr(ref_policy, "actor"):
                    ref_policy.actor.to(self.device)
                train_info = self.trainer[agent_id].train(
                    self.buffer[agent_id],
                    ref_policy=ref_policy,
                    is_adversary=True,
                )
            else:
                train_info = self.trainer[agent_id].train(self.buffer[agent_id])

            new_actions_logprob, _ = self.trainer[agent_id].policy.actor.evaluate_actions(
                self.buffer[agent_id].obs[:-1].reshape(-1, *self.buffer[agent_id].obs.shape[2:]),
                self.buffer[agent_id].rnn_states[0:1].reshape(-1, *self.buffer[agent_id].rnn_states.shape[2:]),
                self.buffer[agent_id].actions.reshape(-1, *self.buffer[agent_id].actions.shape[2:]),
                self.buffer[agent_id].masks[:-1].reshape(-1, *self.buffer[agent_id].masks.shape[2:]),
                available_actions,
                self.buffer[agent_id].active_masks[:-1].reshape(-1, *self.buffer[agent_id].active_masks.shape[2:])
            )

            factor = factor * _t2n(torch.prod(torch.exp(new_actions_logprob - old_actions_logprob), dim=-1).reshape(self.episode_length, self.n_rollout_threads, 1))
            train_infos.append(train_info)
            self.buffer[agent_id].after_update()

        return train_infos
