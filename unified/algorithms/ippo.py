import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gae(rewards, values, next_value, dones, gamma=0.99, lam=0.95):
    rewards = rewards.to(torch.float32)
    values = values.to(torch.float32)
    next_value = next_value.to(torch.float32)
    dones = dones.to(torch.float32)

    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for t in range(rewards.size(0) - 1, -1, -1):
        non_term = 1.0 - dones[t]
        nv = next_value if t == rewards.size(0) - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * non_term - values[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    return adv, adv + values


def ppo_update_mpe(
    agent,
    opt,
    obs,
    act,
    lp,
    adv,
    ret,
    mask,
    k_epochs=4,
    clip=0.2,
    ent_coef=0.01,
):
    full_dim = obs.shape[-1]
    b_obs = obs.reshape(-1, full_dim)
    b_act = act.reshape(-1)
    b_lp = lp.reshape(-1)
    b_adv = adv.reshape(-1)
    b_ret = ret.reshape(-1)
    b_mask = mask.reshape(-1)

    for _ in range(k_epochs):
        feat = agent.net(b_obs[:, : agent.obs_dim])
        obs_mask = b_obs[:, agent.obs_dim :].reshape(-1, agent.action_dim)
        logits, vals = agent.forward_heads(feat, obs_mask)

        probs = F.softmax(logits, dim=-1)
        curr_lp = torch.log(torch.gather(probs, -1, b_act.unsqueeze(-1)) + 1e-8).squeeze()
        ratio = torch.exp(curr_lp - b_lp)

        surr1 = ratio * b_adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * b_adv
        pol_loss = -torch.min(surr1, surr2) * b_mask

        ent = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
        loss = pol_loss.mean() + 0.5 * ((vals - b_ret) ** 2).mean() - ent_coef * ent

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
        opt.step()


def ppo_update_overcooked(
    agent,
    opt,
    flat_obs,
    flat_act,
    flat_lp,
    flat_adv,
    flat_ret,
    clip=0.2,
    ent_coef=0.1,
):
    for _ in range(4):
        _, new_lp, ent, new_v, _ = agent.get_action_and_value(flat_obs, flat_act)
        ratio = torch.exp(new_lp - flat_lp)
        surr1 = ratio * flat_adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * flat_adv
        loss_p = -torch.min(surr1, surr2).mean()
        loss_v = 0.5 * ((new_v.flatten() - flat_ret) ** 2).mean()
        loss = loss_p + loss_v - ent_coef * ent.mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
