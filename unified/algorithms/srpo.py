import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import kl


def srpo_update_mpe(
    agent,
    opt,
    obs,
    act,
    lp,
    adv,
    ret,
    mask,
    ref_probs,
    risk,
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
    b_ref = ref_probs.reshape(-1, ref_probs.shape[-1]) if ref_probs is not None else None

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

        kl_term = 0.0
        if b_ref is not None:
            kl_div = (b_ref * (torch.log(b_ref + 1e-8) - F.log_softmax(logits, dim=-1))).sum(-1)
            kl_term = (risk * kl_div * b_mask).mean()

        ent = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
        loss = pol_loss.mean() + 0.5 * ((vals - b_ret) ** 2).mean() - ent_coef * ent + kl_term

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
        opt.step()


def srpo_update_overcooked(
    agent,
    opt,
    flat_obs,
    flat_act,
    flat_lp,
    flat_adv,
    flat_ret,
    ref_model,
    kl_coef,
    entropy_coeff,
    clip=0.2,
):
    for _ in range(4):
        _, new_lp, ent, new_v, curr_dist = agent.get_action_and_value(flat_obs, flat_act)
        ratio = torch.exp(new_lp - flat_lp)
        surr1 = ratio * flat_adv
        surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * flat_adv
        loss_p = -torch.min(surr1, surr2).mean()
        loss_v = 0.5 * ((new_v.flatten() - flat_ret) ** 2).mean()
        if ref_model is None:
            loss = loss_p + loss_v - entropy_coeff * ent.mean()
        else:
            with torch.no_grad():
                _, _, _, _, ref_dist = ref_model.get_action_and_value(flat_obs)
            kl_div = kl.kl_divergence(ref_dist, curr_dist).mean()
            loss = loss_p + loss_v + kl_coef * kl_div

        opt.zero_grad()
        loss.backward()
        opt.step()
