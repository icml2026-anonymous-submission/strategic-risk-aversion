import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class MPEAgent(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.action_dim = action_dim
        self.obs_dim = input_dim - action_dim
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, 0.01)

    def forward_heads(self, feat, mask):
        logits = self.actor(feat)
        logits = logits.masked_fill(mask < 0.5, -1e9)
        return logits, self.critic(feat).squeeze(-1)

    def get_action(self, x, hidden=None):
        obs, mask = x[:, : self.obs_dim], x[:, self.obs_dim :]
        feat = self.net(obs)
        logits, val = self.forward_heads(feat, mask)
        probs = F.softmax(logits, dim=-1)
        action = torch.multinomial(probs, 1).squeeze(-1)
        lp = torch.gather(torch.log(probs + 1e-8), -1, action.unsqueeze(-1)).squeeze(-1)
        return action, lp, val, None


class OvercookedAgent(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x), probs
