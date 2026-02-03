import torch
import torch.nn as nn

from unified.utils.hanabi.util import get_shape_from_obs_space
from unified.algorithms.hanabi.utils.act import ACTLayer
from unified.algorithms.hanabi.utils.cnn import CNNBase
from unified.algorithms.hanabi.utils.mlp import MLPBase
from unified.algorithms.hanabi.utils.rnn import RNNLayer
from unified.algorithms.hanabi.utils.util import init
from unified.algorithms.hanabi.utils.popart import PopArt


class Actor(nn.Module):
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super().__init__()
        self.device = device

        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._gain = args.gain
        self.hidden_size = args.hidden_size

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) == 3:
            self.base = CNNBase(args, obs_shape)
        else:
            self.base = MLPBase(args, obs_shape)

        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain, args)
        self.to(self.device)

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        if obs is None:
            raise ValueError("obs is required for actor forward.")
        x = self.base(obs)

        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            x, rnn_states = self.rnn(x, rnn_states, masks)

        actions, action_log_probs = self.act(x, available_actions, deterministic)
        return actions, action_log_probs, rnn_states

    def get_probs(self, obs, rnn_states, masks, available_actions=None):
        x = self.base(obs)
        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            x, rnn_states = self.rnn(x, rnn_states, masks)
        return self.act.get_probs(x, available_actions)

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        x = self.base(obs)
        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            x, rnn_states = self.rnn(x, rnn_states, masks)
        action_log_probs, dist_entropy = self.act.evaluate_actions(x, action, available_actions, active_masks)
        return action_log_probs, dist_entropy

    def evaluate_actions_with_dist(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        x = self.base(obs)
        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            x, rnn_states = self.rnn(x, rnn_states, masks)
        action_log_probs, dist_entropy, dist = self.act.evaluate_actions_with_dist(
            x, action, available_actions, active_masks
        )
        return action_log_probs, dist_entropy, dist


class Critic(nn.Module):
    def __init__(self, args, obs_space, device=torch.device("cpu")):
        super().__init__()
        self.device = device

        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self.hidden_size = args.hidden_size

        obs_shape = get_shape_from_obs_space(obs_space)
        if len(obs_shape) == 3:
            self.base = CNNBase(args, obs_shape)
        else:
            self.base = MLPBase(args, obs_shape)

        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = PopArt(self.hidden_size, 1, device=self.device)
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(self.device)

    def forward(self, obs, rnn_states, masks):
        x = self.base(obs)
        if self._use_recurrent_policy or self._use_naive_recurrent_policy:
            x, rnn_states = self.rnn(x, rnn_states, masks)
        values = self.v_out(x)
        return values, rnn_states
