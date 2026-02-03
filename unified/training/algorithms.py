import copy
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F

from unified.algorithms import MPEAgent, OvercookedAgent
from unified.algorithms.ippo import compute_gae, ppo_update_mpe, ppo_update_overcooked
from unified.algorithms.srpo import srpo_update_mpe, srpo_update_overcooked
from unified.utils.torch_utils import select_device


class IPPOTrainer:
    def __init__(self, env, lr=6e-4, entropy_coef=0.01):
        self.env = env
        self.device = select_device()
        self.lr = lr
        self.entropy_coef = entropy_coef

    def train(self, steps):
        raise NotImplementedError


class SRPOTrainer:
    def __init__(self, env, lr=6e-4, entropy_coef=0.01, risk=0.1):
        self.env = env
        self.device = select_device()
        self.lr = lr
        self.entropy_coef = entropy_coef
        self.risk = risk

    def train(self, steps):
        raise NotImplementedError


class MPEIPPOTrainer(IPPOTrainer):
    def train(self, steps):
        num_envs, num_steps = self.env.num_envs, 128
        gamma, gae_lambda = 0.99, 0.95

        c1 = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)
        c2 = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)
        runner = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)

        opt_c1 = optim.Adam(c1.parameters(), lr=self.lr)
        opt_c2 = optim.Adam(c2.parameters(), lr=self.lr)

        t_obs = torch.zeros((num_steps, num_envs, self.env.num_agents, self.env.obs_dim + self.env.action_dim), device=self.device)
        t_act = torch.zeros((num_steps, num_envs, self.env.num_agents), dtype=torch.long, device=self.device)
        t_lp = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_rew = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_val = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_done = torch.zeros((num_steps, num_envs), device=self.device)
        t_active = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)

        rewards_log = []
        for update in range(1, steps // (num_envs * num_steps) + 1):
            obs, active = self.env.reset()
            obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
            active = torch.tensor(active, dtype=torch.float32, device=self.device)

            for t in range(num_steps):
                with torch.no_grad():
                    a1, lp1, v1, _ = c1.get_action(obs[:, 0])
                    a2, lp2, v2, _ = c2.get_action(obs[:, 1])
                    ar, lpr, vr, _ = runner.get_action(obs[:, 2])

                act_np = np.stack([a1.cpu().numpy(), a2.cpu().numpy(), ar.cpu().numpy()], axis=1)
                out = self.env.step(act_np)

                t_obs[t] = obs
                t_active[t] = active
                t_act[t, :, 0] = a1
                t_act[t, :, 1] = a2
                t_act[t, :, 2] = ar
                t_lp[t, :, 0] = lp1
                t_lp[t, :, 1] = lp2
                t_lp[t, :, 2] = lpr
                t_val[t, :, 0] = v1
                t_val[t, :, 1] = v2
                t_val[t, :, 2] = vr
                t_rew[t] = torch.tensor(out.rewards, device=self.device)
                t_done[t] = torch.tensor(out.dones, device=self.device)

                obs = torch.tensor(out.obs, dtype=torch.float32, device=self.device)
                active = torch.tensor(out.active, dtype=torch.float32, device=self.device)

            def do_update(agent, opt, p_idx):
                with torch.no_grad():
                    _, _, nv, _ = agent.get_action(obs[:, p_idx])
                    adv, ret = compute_gae(t_rew[:, :, p_idx], t_val[:, :, p_idx], nv, t_done, gamma, gae_lambda)
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ppo_update_mpe(agent, opt, t_obs[:, :, p_idx], t_act[:, :, p_idx], t_lp[:, :, p_idx], adv, ret, t_active[:, :, p_idx], k_epochs=4, clip=0.2, ent_coef=self.entropy_coef)

            do_update(c1, opt_c1, 0)
            do_update(c2, opt_c2, 1)

            if update % 5 == 0:
                rewards_log.append(float(t_rew.mean().item()))

        return [c1, c2, runner], rewards_log


class MPESRPOTrainer(SRPOTrainer):
    def train(self, steps):
        num_envs, num_steps = self.env.num_envs, 128
        half = num_envs // 2
        gamma, gae_lambda = 0.99, 0.95

        c1 = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)
        c2 = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)
        r1 = MPEAgent(self.env.obs_dim + self.env.action_dim, self.env.action_dim).to(self.device)
        adv1 = copy.deepcopy(c1).to(self.device)
        adv2 = copy.deepcopy(c2).to(self.device)

        opt_c1 = optim.Adam(c1.parameters(), lr=self.lr)
        opt_c2 = optim.Adam(c2.parameters(), lr=self.lr)
        opt_a1 = optim.Adam(adv1.parameters(), lr=self.lr)
        opt_a2 = optim.Adam(adv2.parameters(), lr=self.lr)

        t_obs = torch.zeros((num_steps, num_envs, self.env.num_agents, self.env.obs_dim + self.env.action_dim), device=self.device)
        t_act = torch.zeros((num_steps, num_envs, self.env.num_agents), dtype=torch.long, device=self.device)
        t_lp = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_rew = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_val = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)
        t_done = torch.zeros((num_steps, num_envs), device=self.device)
        t_active = torch.zeros((num_steps, num_envs, self.env.num_agents), device=self.device)

        rewards_log = []
        for update in range(1, steps // (num_envs * num_steps) + 1):
            obs, active = self.env.reset()
            obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
            active = torch.tensor(active, dtype=torch.float32, device=self.device)

            for t in range(num_steps):
                with torch.no_grad():
                    c1_a, lp1_a, v1_a, _ = c1.get_action(obs[:half, 0])
                    c2_a, lp2_a, v2_a, _ = adv2.get_action(obs[:half, 1])
                    rn_a, lpr_a, vr_a, _ = r1.get_action(obs[:half, 2])

                    c1_b, lp1_b, v1_b, _ = adv1.get_action(obs[half:, 0])
                    c2_b, lp2_b, v2_b, _ = c2.get_action(obs[half:, 1])
                    rn_b, lpr_b, vr_b, _ = r1.get_action(obs[half:, 2])

                act1 = torch.cat([c1_a, c1_b])
                act2 = torch.cat([c2_a, c2_b])
                act3 = torch.cat([rn_a, rn_b])
                act_np = np.stack([act1.cpu().numpy(), act2.cpu().numpy(), act3.cpu().numpy()], axis=1)

                out = self.env.step(act_np)
                t_obs[t] = obs
                t_active[t] = active
                t_act[t, :, 0] = act1
                t_act[t, :, 1] = act2
                t_act[t, :, 2] = act3

                t_lp[t, :half, 0] = lp1_a
                t_lp[t, half:, 0] = lp1_b
                t_lp[t, :half, 1] = lp2_a
                t_lp[t, half:, 1] = lp2_b
                t_lp[t, :half, 2] = lpr_a
                t_lp[t, half:, 2] = lpr_b

                t_val[t, :half, 0] = v1_a
                t_val[t, half:, 0] = v1_b
                t_val[t, :half, 1] = v2_a
                t_val[t, half:, 1] = v2_b
                t_val[t, :half, 2] = vr_a
                t_val[t, half:, 2] = vr_b

                t_rew[t] = torch.tensor(out.rewards, device=self.device)
                t_done[t] = torch.tensor(out.dones, device=self.device)

                obs = torch.tensor(out.obs, dtype=torch.float32, device=self.device)
                active = torch.tensor(out.active, dtype=torch.float32, device=self.device)

            def do_update(agent, opt, p_idx, subset_slice, ref=None, inv=False, epochs=4):
                with torch.no_grad():
                    _, _, nv, _ = agent.get_action(obs[subset_slice, p_idx])
                    r_use = -t_rew[:, subset_slice, p_idx] if inv else t_rew[:, subset_slice, p_idx]
                    adv, ret = compute_gae(r_use, t_val[:, subset_slice, p_idx], nv, t_done[:, subset_slice], gamma, gae_lambda)
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                    ref_p = None
                    if ref is not None:
                        sub_obs = t_obs[:, subset_slice, p_idx].reshape(-1, self.env.obs_dim + self.env.action_dim)
                        mask = sub_obs[:, ref.obs_dim :].reshape(-1, ref.action_dim)
                        l, _ = ref.forward_heads(ref.net(sub_obs[:, : ref.obs_dim]), mask)
                        ref_p = F.softmax(l, -1).view(num_steps, -1, ref.action_dim)

                srpo_update_mpe(agent, opt, t_obs[:, subset_slice, p_idx], t_act[:, subset_slice, p_idx], t_lp[:, subset_slice, p_idx], adv, ret, t_active[:, subset_slice, p_idx], ref_p, self.risk, k_epochs=epochs, clip=0.2, ent_coef=self.entropy_coef)

            do_update(c1, opt_c1, 0, slice(0, half))
            do_update(c2, opt_c2, 1, slice(half, num_envs))
            do_update(adv2, opt_a2, 1, slice(0, half), ref=c2, inv=True)
            do_update(adv1, opt_a1, 0, slice(half, num_envs), ref=c1, inv=True)

            if update % 5 == 0:
                rewards_log.append(float(t_rew.mean().item()))

        return [c1, c2, r1, adv1, adv2], rewards_log


class OvercookedIPPOTrainer(IPPOTrainer):
    def train(self, steps):
        num_envs, num_steps = self.env.num_envs, 128
        cpu_device = torch.device("cpu")

        agent1 = OvercookedAgent(self.env.obs_dim, self.env.action_dim).to(cpu_device)
        agent2 = OvercookedAgent(self.env.obs_dim, self.env.action_dim).to(cpu_device)
        opt1 = optim.Adam(agent1.parameters(), lr=self.lr)
        opt2 = optim.Adam(agent2.parameters(), lr=self.lr)

        obs_buf = torch.zeros((num_steps, num_envs, self.env.obs_dim), dtype=torch.float32, device=cpu_device)
        a1_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=cpu_device)
        a2_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=cpu_device)
        lp1_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        lp2_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        v1_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        v2_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        rew_buf = torch.zeros((num_steps, num_envs, self.env.num_agents), dtype=torch.float32, device=cpu_device)
        done_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)

        rewards_log = []
        total_updates = steps // (num_steps * num_envs) + 1

        obs, _ = self.env.reset()
        obs = torch.as_tensor(obs, dtype=torch.float32, device=cpu_device)

        for update in range(1, total_updates):
            obs, _ = self.env.reset()
            obs = torch.as_tensor(obs, dtype=torch.float32, device=cpu_device)
            for step in range(num_steps):
                obs_buf[step] = obs
                with torch.no_grad():
                    a1, lp1, _, v1, _ = agent1.get_action_and_value(obs)
                    a2, lp2, _, v2, _ = agent2.get_action_and_value(obs)

                a1_buf[step], a2_buf[step] = a1.long(), a2.long()
                lp1_buf[step], lp2_buf[step] = lp1, lp2
                v1_buf[step], v2_buf[step] = v1.flatten(), v2.flatten()

                actions = np.stack([a1.numpy(), a2.numpy()], axis=1)
                out = self.env.step(actions)

                rew_buf[step] = torch.as_tensor(out.rewards, dtype=torch.float32)
                done_buf[step] = torch.as_tensor(out.dones, dtype=torch.float32)
                obs = torch.as_tensor(out.obs, dtype=torch.float32, device=cpu_device)

            agent1.to(self.device)
            agent2.to(self.device)

            with torch.no_grad():
                gpu_obs = obs.to(self.device)
                _, _, _, next_v1, _ = agent1.get_action_and_value(gpu_obs)
                _, _, _, next_v2, _ = agent2.get_action_and_value(gpu_obs)

            def update_agent(agent, opt, b_obs, b_a, b_lp, b_v, b_rew, b_done, next_v, agent_idx):
                dev_obs = b_obs.to(self.device)
                dev_a = b_a.to(self.device)
                dev_lp = b_lp.to(self.device)
                dev_v = b_v.to(self.device)
                dev_done = b_done.to(self.device)
                dev_rew = b_rew.to(self.device)

                agent_rewards = dev_rew[:, :, agent_idx]
                adv, ret = compute_gae(agent_rewards, dev_v, next_v.flatten(), dev_done)

                flat_obs = dev_obs.view(-1, self.env.obs_dim)
                flat_a = dev_a.view(-1).long()
                flat_lp = dev_lp.view(-1)
                flat_adv = adv.view(-1)
                flat_ret = ret.view(-1)

                ppo_update_overcooked(agent, opt, flat_obs, flat_a, flat_lp, flat_adv, flat_ret)
                return agent_rewards.mean().item()

            r1 = update_agent(agent1, opt1, obs_buf, a1_buf, lp1_buf, v1_buf, rew_buf, done_buf, next_v1, 0)
            r2 = update_agent(agent2, opt2, obs_buf, a2_buf, lp2_buf, v2_buf, rew_buf, done_buf, next_v2, 1)

            agent1.to(cpu_device)
            agent2.to(cpu_device)

            if update % 10 == 0:
                rewards_log.append([float(r1), float(r2)])

        return [agent1, agent2], rewards_log


class OvercookedSRPOTrainer(SRPOTrainer):
    def train(self, steps):
        num_envs, num_steps = self.env.num_envs, 128
        cpu_device = torch.device("cpu")

        p1 = OvercookedAgent(self.env.obs_dim, self.env.action_dim).to(cpu_device)
        p2 = OvercookedAgent(self.env.obs_dim, self.env.action_dim).to(cpu_device)
        adv1 = copy.deepcopy(p1).to(cpu_device)
        adv2 = copy.deepcopy(p2).to(cpu_device)

        opts = {
            "p1": optim.Adam(p1.parameters(), lr=self.lr),
            "p2": optim.Adam(p2.parameters(), lr=self.lr),
            "adv1": optim.Adam(adv1.parameters(), lr=self.lr),
            "adv2": optim.Adam(adv2.parameters(), lr=self.lr),
        }

        obs_buf = torch.zeros((num_steps, num_envs, self.env.obs_dim), dtype=torch.float32, device=cpu_device)
        rew_buf = torch.zeros((num_steps, num_envs, self.env.num_agents), dtype=torch.float32, device=cpu_device)
        done_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)

        a1_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=cpu_device)
        a2_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=cpu_device)
        lp1_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        lp2_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        v1_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)
        v2_buf = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=cpu_device)

        rewards_log = []
        total_updates = steps // (num_steps * num_envs) + 1

        obs, _ = self.env.reset()
        obs = torch.as_tensor(obs, dtype=torch.float32, device=cpu_device)

        for update in range(1, total_updates):
            def update_step(agent, opt, b_obs, b_a, b_lp, b_v, b_rew, b_done, next_val, ref_model, reward_idx, maximize_reward=True):
                dev_obs = b_obs.to(self.device)
                dev_a = b_a.to(self.device)
                dev_lp = b_lp.to(self.device)
                dev_v = b_v.to(self.device)
                dev_done = b_done.to(self.device)
                dev_rew = b_rew.to(self.device)

                r_vec = dev_rew[:, :, reward_idx]
                if not maximize_reward:
                    r_vec = -r_vec

                adv, ret = compute_gae(r_vec, dev_v, next_val.flatten(), dev_done)

                flat_obs = dev_obs.view(-1, self.env.obs_dim)
                flat_a = dev_a.view(-1).long()
                flat_lp = dev_lp.view(-1)
                flat_adv = adv.view(-1)
                flat_ret = ret.view(-1)

                srpo_update_overcooked(agent, opt, flat_obs, flat_a, flat_lp, flat_adv, flat_ret, ref_model, self.risk, self.entropy_coef)

            obs, _ = self.env.reset()
            obs = torch.as_tensor(obs, dtype=torch.float32, device=cpu_device)
            for step in range(num_steps):
                obs_buf[step] = obs
                with torch.no_grad():
                    a_p1, lp_p1, _, v_p1, _ = p1.get_action_and_value(obs)
                    a_adv1, lp_adv1, _, v_adv1, _ = adv1.get_action_and_value(obs)

                a1_buf[step] = a_p1.long()
                a2_buf[step] = a_adv1.long()
                lp1_buf[step] = lp_p1
                lp2_buf[step] = lp_adv1
                v1_buf[step] = v_p1.flatten()
                v2_buf[step] = v_adv1.flatten()

                actions = np.stack([a_p1.numpy(), a_adv1.numpy()], axis=1)
                out = self.env.step(actions)

                rew_buf[step] = torch.as_tensor(out.rewards, dtype=torch.float32)
                done_buf[step] = torch.as_tensor(out.dones, dtype=torch.float32)
                obs = torch.as_tensor(out.obs, dtype=torch.float32, device=cpu_device)

            p1.to(self.device)
            adv1.to(self.device)
            p2.to(self.device)
            with torch.no_grad():
                gpu_obs = obs.to(self.device)
                _, _, _, nv_p1, _ = p1.get_action_and_value(gpu_obs)
                _, _, _, nv_adv1, _ = adv1.get_action_and_value(gpu_obs)

            update_step(p1, opts["p1"], obs_buf, a1_buf, lp1_buf, v1_buf, rew_buf, done_buf, nv_p1, None, 0, True)
            update_step(adv1, opts["adv1"], obs_buf, a2_buf, lp2_buf, v2_buf, rew_buf, done_buf, nv_adv1, p2, 0, False)

            p1.to(cpu_device)
            adv1.to(cpu_device)
            p2.to(cpu_device)

            obs, _ = self.env.reset()
            obs = torch.as_tensor(obs, dtype=torch.float32, device=cpu_device)
            for step in range(num_steps):
                obs_buf[step] = obs
                with torch.no_grad():
                    a_adv2, lp_adv2, _, v_adv2, _ = adv2.get_action_and_value(obs)
                    a_p2, lp_p2, _, v_p2, _ = p2.get_action_and_value(obs)

                a1_buf[step] = a_adv2.long()
                a2_buf[step] = a_p2.long()
                lp1_buf[step] = lp_adv2
                lp2_buf[step] = lp_p2
                v1_buf[step] = v_adv2.flatten()
                v2_buf[step] = v_p2.flatten()

                actions = np.stack([a_adv2.numpy(), a_p2.numpy()], axis=1)
                out = self.env.step(actions)

                rew_buf[step] = torch.as_tensor(out.rewards, dtype=torch.float32)
                done_buf[step] = torch.as_tensor(out.dones, dtype=torch.float32)
                obs = torch.as_tensor(out.obs, dtype=torch.float32, device=cpu_device)

            adv2.to(self.device)
            p2.to(self.device)
            p1.to(self.device)
            with torch.no_grad():
                gpu_obs = obs.to(self.device)
                _, _, _, nv_adv2, _ = adv2.get_action_and_value(gpu_obs)
                _, _, _, nv_p2, _ = p2.get_action_and_value(gpu_obs)

            update_step(adv2, opts["adv2"], obs_buf, a1_buf, lp1_buf, v1_buf, rew_buf, done_buf, nv_adv2, p1, 1, False)
            update_step(p2, opts["p2"], obs_buf, a2_buf, lp2_buf, v2_buf, rew_buf, done_buf, nv_p2, None, 1, True)

            adv2.to(cpu_device)
            p2.to(cpu_device)
            p1.to(cpu_device)

            if update % 10 == 0:
                rewards_log.append([float(rew_buf[:, :, 0].mean().item()), float(rew_buf[:, :, 1].mean().item())])

        return [p1, p2, adv1, adv2], rewards_log
