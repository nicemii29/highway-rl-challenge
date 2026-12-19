"""DQN agent, full-action replay buffer and hyperparameters for merge-v0.

Extracted from merge-v0.ipynb (Steps 1 and 3) without changing its behaviour.
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import DiscreteQ

# Hyperparameters
DQN_CONFIG = dict(
    discount=1.0,              # matches the evaluation metric (undiscounted return)
    lr=1e-3,                   # Stage 1 learning rate (Stage 2 uses 5e-4)
    weight_decay=1e-4,
    batch_size=1024,           # 1024 states x 5 actions
    target_tau=0.01,           # target network soft update
    ema_tau=0.002,             # moving average of the submitted weights
    hidden_dim=384,
    hidden_depth=3,
    rank_coef=1.0,             # regret loss coefficient
    q_temperature=0.03,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FullActionReplayBuffer(object):
    """Ring buffer that stores one tensor per field (batched add).

    Unlike a standard DQN buffer, a single entry can hold the outcome of all five actions
    from the same state (next_obs[5], reward[5], done[5]) or their rollout returns (returns[5]).
    """

    def __init__(self, capacity, **shapes):
        self.capacity, self.idx, self.full = capacity, 0, False
        self.data = {name: torch.empty((capacity, *shape)) for name, shape in shapes.items()}

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, **batch):
        n = len(next(iter(batch.values())))
        pos = (self.idx + np.arange(n)) % self.capacity
        for name, value in batch.items():
            self.data[name][pos] = torch.from_numpy(np.asarray(value, dtype=np.float32))
        self.full = self.full or self.idx + n >= self.capacity
        self.idx = (self.idx + n) % self.capacity

    def sample(self, batch_size, device):
        k = torch.randint(0, len(self), (batch_size,))
        return {name: value[k].to(device) for name, value in self.data.items()}


class DQNAgent(object):
    """act(): epsilon-greedy for training, greedy for evaluation.
    update_td(): Stage 1 full-action Double DQN.
    update_rollout(): Stage 2+ rollout-return regression with regret loss.
    """

    def __init__(
        self, obs_dim, action_dim, device,
        discount, lr, weight_decay, batch_size,
        target_tau, ema_tau, hidden_dim, hidden_depth,
        rank_coef, q_temperature,
    ):
        self.action_dim = action_dim
        self.device = torch.device(device)
        self.discount, self.base_lr, self.batch_size = discount, lr, batch_size
        self.target_tau, self.ema_tau = target_tau, ema_tau
        self.rank_coef, self.q_temperature = rank_coef, q_temperature
        self.epsilon = 0.0

        self.q_network = DiscreteQ(obs_dim, action_dim, hidden_dim, hidden_depth).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network)   # for TD targets
        self.ema_q_network = copy.deepcopy(self.q_network)      # for rollouts and submission (weight average)
        self.weight_decay = weight_decay
        self.reset_optimizer(lr)
        self.train(True)

    def reset_optimizer(self, lr):
        self.base_lr = lr
        self.q_optimizer = torch.optim.AdamW(self.q_network.parameters(), lr=lr, weight_decay=self.weight_decay)

    def set_progress(self, fraction):
        for group in self.q_optimizer.param_groups:
            group["lr"] = self.base_lr * min(1.0, max(0.02, 1.3 * (1.0 - fraction)))

    def train(self, training=True):
        self.training = training
        self.q_network.train(training)

    def act(self, obs, sample=False):
        """sample=True: epsilon-greedy training, sample=False: greedy evaluation."""
        obs = torch.FloatTensor(obs).to(self.device)
        obs = obs.unsqueeze(0)

        if self.epsilon > np.random.random() and sample:
            return int(np.random.randint(self.action_dim))
        with torch.no_grad():
            q_value = self.q_network(obs)
            action = torch.argmax(q_value, dim=-1)
        return int(action.detach().cpu().numpy()[0])

    def _optimize(self, loss):
        self.q_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 5.0)
        self.q_optimizer.step()
        with torch.no_grad():
            for p, target, ema in zip(self.q_network.parameters(), self.target_q_network.parameters(),
                                      self.ema_q_network.parameters()):
                target.lerp_(p, self.target_tau)
                ema.lerp_(p, self.ema_tau)
        return float(loss.item())

    def update_td(self, batch):
        """Stage 1: full-action Double DQN."""
        next_obs = batch["next_obs"].flatten(0, 1)                      # (B*5, obs_dim)
        with torch.no_grad():
            next_action = self.q_network(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_q_network(next_obs).gather(1, next_action).reshape(-1, self.action_dim)
            target = batch["reward"] + self.discount * (1.0 - batch["done"]) * next_q
        return self._optimize(F.mse_loss(self.q_network(batch["obs"]), target))

    def update_rollout(self, batch):
        """Stage 2: regression on real rollout returns + expected regret minimisation."""
        target = batch["returns"]
        q = self.q_network(batch["obs"])
        policy = F.softmax(q / self.q_temperature, dim=1)
        regret = target.max(dim=1, keepdim=True)[0] - target
        loss = F.mse_loss(q, target) + self.rank_coef * (policy * regret).sum(dim=1).mean()
        return self._optimize(loss)
