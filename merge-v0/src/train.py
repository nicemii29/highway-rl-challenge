"""Four-stage training pipeline for merge-v0 (Numba simulator, training only).

Stage 1  Full-action Double DQN with a residual dueling Q-network
Stage 2  Rollout policy iteration with return targets and regret loss
Stage 3  Search expert iteration using value-guided beam search
Stage 4  Failure mining with targeted resampling of difficult initial states

Usage (from the ``merge-v0`` directory):

    python -m src.train --out-dir runs            # full run (about seven hours on a Colab GPU)
    python -m src.train --out-dir smoke --smoke   # tiny iteration counts, checks the pipeline only

Checkpoints (Stage1.pt, Stage2.pt, Stage3.pt, Best.pt) are written to ``--out-dir``. Existing stage
checkpoints there are reused and their stages skipped, as in the notebook; use a fresh directory
for a clean run. Parallel random sampling may prevent bit-for-bit reproducibility.

Extracted from merge-v0.ipynb (Steps 4.1-4.4) without changing the training logic.
"""

import argparse
import os
import time

import numpy as np
import torch

from .agent import DQN_CONFIG, DQNAgent, FullActionReplayBuffer, set_seed
from .simulator import (
    ACTION_DIM, N_STATE, OBS_DIM, check_env_config, expand_batch, observe_batch, reset_batch,
    seed_numba, seeded_state, step_batch, timer_from_position, verify_simulator,
)

TRAIN_SEED = 0
STAGE1_ITERS, STAGE1_ENVS = 2500, 2048
STAGE2_ITERS, STAGE2_ENVS = 5000, 512
UPDATES_PER_ITER = 4
EVAL_EVERY = 250
VALID_SEEDS = range(1_000_000, 1_010_000)   # large sample needed to catch rare collisions
HARD_RETURN, HARD_START_PROB = 13.5, 0.15   # initial states below this return restart with 15% probability
EPISODE_LIMIT = 30                          # safety limit during training (normal episodes take ~17 steps)

STAGE3_ITERS = 8000
STAGE3_VALID_SEEDS = range(1_000_000, 1_020_000)
EXPERT_EVERY, EXPERT_STARTS, BEAM_WIDTH = 10, 128, 16

STAGE4_ROUNDS, STAGE4_ITERS = 3, 1500
MINE_BATCHES, MINE_BATCH = 20, 20_000       # 400,000 initial states checked per round
STAGE4_VALID_SEEDS = range(1_000_000, 1_050_000)
STAGE4_HARD_START_PROB = 0.3


# ---------------------------------------------------------------------------
# Rollouts and parallel environments
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy(network, O):
    device = next(network.parameters()).device
    return network(torch.from_numpy(O).to(device)).argmax(dim=1).cpu().numpy()


def rollout_returns(network, S, phase, t, last_action):
    """(return, steps, collision) of driving each state to termination with network's greedy policy."""
    n = len(S)
    G, L, C = np.zeros(n), np.zeros(n), np.zeros(n)
    idx, S, t, a = np.arange(n), S.copy(), t.copy(), last_action.copy()
    while len(idx):
        O = np.empty((len(idx), OBS_DIM), np.float32)
        observe_batch(S, phase, t, a, O)
        a = greedy(network, O)
        R, D = np.empty(len(idx)), np.empty(len(idx), np.bool_)
        step_batch(S, a, R, D)
        G[idx] += R; L[idx] += 1; C[idx] = S[:, 0, 8]
        t += 1
        keep = ~D & (t < 40)
        idx, S, phase, t, a = idx[keep], S[keep], phase[keep], t[keep], a[keep]
    return G, L, C


def evaluate_fast(network, seeds):
    S = np.stack([seeded_state(s) for s in seeds])
    n = len(S)
    return rollout_returns(network, S, np.stack([timer_from_position(s) for s in S]),
                           np.zeros(n, np.int64), np.full(n, -1, np.int64))


class ParallelMerge:
    """Parallel environments. expand() runs all five actions from the current states."""

    def __init__(self, n, epsilons, hard_start_prob=HARD_START_PROB):
        self.n, self.ids = n, np.arange(n)
        self.hard_start_prob = hard_start_prob
        self.S = np.zeros((n, 5, N_STATE)); self.phase = np.zeros((n, 4))
        self.t = np.zeros(n, np.int64); self.a = np.zeros(n, np.int64)
        self.eps = np.random.choice(epsilons, n)          # Ape-X style: a different exploration rate per env
        self.O = np.zeros((n, OBS_DIM), np.float32)
        self.next_S = np.zeros((n, 5, 5, N_STATE)); self.next_O = np.zeros((n, 5, OBS_DIM), np.float32)
        self.R = np.zeros((n, 5)); self.D = np.zeros((n, 5), np.bool_)
        self.hard, self.hard_count = np.zeros((4096, 5, N_STATE)), 0      # store of failed initial states
        self.S0 = np.zeros_like(self.S)
        self._reset(np.ones(n, np.bool_))

    def _reset(self, mask):
        reset_batch(self.S, self.phase, self.t, self.a, mask)
        if self.hard_count >= 64:                                         # some new episodes restart from failed initial states
            k = np.nonzero(mask & (np.random.random(self.n) < self.hard_start_prob))[0]
            pick = np.random.randint(0, min(self.hard_count, len(self.hard)), len(k))
            self.S[k] = self.hard[pick]
            for j in k:
                self.phase[j] = timer_from_position(self.S[j])
        self.S0[mask] = self.S[mask]

    def add_hard(self, S0):
        for s in S0:
            self.hard[self.hard_count % len(self.hard)] = s
            self.hard_count += 1

    def expand(self):
        observe_batch(self.S, self.phase, self.t, self.a, self.O)
        expand_batch(self.S, self.phase, self.t, self.next_S, self.next_O, self.R, self.D)

    def advance(self, actions, force_random=False):
        explore = np.random.random(self.n) < (1.0 if force_random else self.eps)
        actions = np.where(explore, np.random.randint(0, 5, self.n), actions)
        self.S[:] = self.next_S[self.ids, actions]
        self.t += 1; self.a[:] = actions
        done = self.D[self.ids, actions] | (self.t > EPISODE_LIMIT)
        self._reset(done)


class TrainingLog:
    """Validation, best-checkpoint selection and learning-curve history."""

    def __init__(self, out_dir, valid_seeds=VALID_SEEDS):
        self.out_dir = out_dir
        self.best_path = os.path.join(out_dir, "Best.pt")
        self.valid_seeds = valid_seeds
        self.best_return = -np.inf
        self.start = time.time()
        self.history = {"stage": [], "iter": [], "valid_return": [], "crash_rate": [], "minutes": []}

    def new_selection(self, valid_seeds):
        """Re-select the best model on a (larger) validation set, keeping the elapsed-time axis."""
        self.valid_seeds, self.best_return = valid_seeds, -np.inf
        self.start = time.time() - 60 * self.history["minutes"][-1]

    def validate(self, agent, stage, it, loss):
        G, L, C = evaluate_fast(agent.ema_q_network, self.valid_seeds)
        improved = G.mean() > self.best_return
        if improved:
            self.best_return = float(G.mean())
            torch.save({k: v.detach().cpu().clone() for k, v in agent.ema_q_network.state_dict().items()}, self.best_path)
        for key, value in zip(self.history, (stage, it, float(G.mean()), float(C.mean()), (time.time() - self.start) / 60)):
            self.history[key].append(value)
        print(f"[Stage {stage}] iter {it:5d}  {self.history['minutes'][-1]:5.1f} min  loss {loss:.4f}  "
              f"valid return {G.mean():.4f}  steps {L.mean():.2f}  crash {C.mean():.2%}{'  <- best' if improved else ''}", flush=True)

    def print_history(self, start=0):
        for row in list(zip(*self.history.values()))[start:]:
            print("[Stage {}] iter {:5d}  valid return {:.4f}  crash {:.2%}  {:5.1f} min".format(*row))


def _fresh_agent(device, weights, ema_tau, lr):
    agent = DQNAgent(OBS_DIM, ACTION_DIM, device, **{**DQN_CONFIG, "ema_tau": ema_tau})
    for network in (agent.q_network, agent.target_q_network, agent.ema_q_network):
        network.load_state_dict(weights)
    agent.reset_optimizer(lr)
    return agent


# ---------------------------------------------------------------------------
# Stages 1 and 2
# ---------------------------------------------------------------------------

def train_stage1(agent, log, device, iters=STAGE1_ITERS, n_envs=STAGE1_ENVS):
    """Full-action Double DQN: TD targets from the outcome of all five actions in each state."""
    envs = ParallelMerge(n_envs, [0.01, 0.03, 0.1, 0.3])
    buffer = FullActionReplayBuffer(500_000, obs=(OBS_DIM,), next_obs=(5, OBS_DIM), reward=(5,), done=(5,))
    for it in range(1, iters + 1):
        agent.set_progress(it / iters)
        envs.expand()
        buffer.add(obs=envs.O, next_obs=envs.next_O, reward=envs.R, done=envs.D)
        envs.advance(greedy(agent.q_network, envs.O), force_random=it <= 10)
        for _ in range(UPDATES_PER_ITER):
            loss = agent.update_td(buffer.sample(agent.batch_size, device))
        if it % EVAL_EVERY == 0:
            log.validate(agent, 1, it, loss)
    agent.ema_q_network.load_state_dict(torch.load(log.best_path, map_location=device, weights_only=True))


def train_stage2(agent, log, device, iters=STAGE2_ITERS, n_envs=STAGE2_ENVS):
    """Rollout policy iteration: Q targets are real returns of each action followed by the EMA policy."""
    agent.q_network.load_state_dict(agent.ema_q_network.state_dict())
    agent.reset_optimizer(5e-4)
    envs = ParallelMerge(n_envs, [0.0, 0.02, 0.05, 0.2])
    buffer = FullActionReplayBuffer(n_envs * 1500, obs=(OBS_DIM,), returns=(5,))
    log.validate(agent, 2, 0, float("nan"))
    loss = float("nan")
    for it in range(1, iters + 1):
        agent.set_progress(it / iters)
        envs.expand()

        # Drive the EMA policy to termination after each of the five actions -> real return is the Q target
        alive = np.nonzero(~envs.D.ravel())[0]
        future = np.zeros(n_envs * 5)
        future[alive] = rollout_returns(
            agent.ema_q_network, envs.next_S.reshape(-1, 5, N_STATE)[alive], np.repeat(envs.phase, 5, axis=0)[alive],
            np.repeat(envs.t + 1, 5)[alive], np.tile(np.arange(5), n_envs)[alive],
        )[0]
        returns = envs.R + future.reshape(-1, 5)
        buffer.add(obs=envs.O, returns=returns)

        # Store initial states where the EMA policy fails badly (collision) and train on them again
        first = envs.t == 0
        if first.any():
            greedy_return = returns[envs.ids, greedy(agent.ema_q_network, envs.O)]
            envs.add_hard(envs.S0[first & (greedy_return < HARD_RETURN)])

        # Half the envs follow the improved policy (rollout argmax), half the current network (DAgger-style mixing)
        use_expert = np.random.random(n_envs) < 0.5
        envs.advance(np.where(use_expert, returns.argmax(axis=1), greedy(agent.q_network, envs.O)))

        if it > 30:
            for _ in range(UPDATES_PER_ITER):
                loss = agent.update_rollout(buffer.sample(agent.batch_size, device))
        if it % EVAL_EVERY == 0:
            log.validate(agent, 2, it, loss)


# ---------------------------------------------------------------------------
# Stage 3: search expert iteration
# ---------------------------------------------------------------------------

@torch.no_grad()
def beam_search(network, S, phase, t, width):
    """Beam search guided by the learned V. Returns (achieved return, action sequence). Training only."""
    device = next(network.parameters()).device
    n = len(S)
    S, root, R, depth = S.copy(), np.arange(n), np.zeros(n), 0
    best, best_seq, seq = np.full(n, -1e9), np.full((n, 40), -1, np.int8), np.zeros((n, 0), np.int8)
    while len(S) and depth < 22:
        m = len(S)
        X, O = np.empty((m, 5, 5, N_STATE)), np.empty((m, 5, OBS_DIM), np.float32)
        r, d = np.empty((m, 5)), np.empty((m, 5), np.bool_)
        expand_batch(S, phase[root], t[root] + depth, X, O, r, d)
        total, d = (R[:, None] + r).ravel(), d.ravel()
        owner, parent, action = np.repeat(root, 5), np.repeat(np.arange(m), 5), np.tile(np.arange(5), m)
        for k in np.nonzero(d)[0]:
            if total[k] > best[owner[k]] + 1e-12:
                best[owner[k]] = total[k]
                best_seq[owner[k]] = -1
                best_seq[owner[k], :depth + 1] = np.append(seq[parent[k]], action[k])
        alive = np.nonzero(~d)[0]
        if len(alive) == 0:
            break
        value = network(torch.from_numpy(O.reshape(-1, OBS_DIM)[alive]).to(device)).max(dim=1)[0].cpu().numpy()
        X, own = X.reshape(-1, 5, N_STATE)[alive], owner[alive]
        # Remove branches that merge into the same physical state (state summarised as one real number)
        key = np.round((X[:, :, :4] * [1., 17.31, 101.7, 3.77]).sum(axis=2) @ [1, .317, .713, .531, .913]
                       + X[:, 0, 5] * 31.3 + X[:, 0, 6] * 7.7, 6)
        order = np.lexsort((-(total[alive] + value), own))
        _, first = np.unique(np.stack([own[order], key[order]], axis=1), axis=0, return_index=True)
        order = order[np.sort(first)]
        # Keep the top `width` per root
        start = np.r_[True, own[order][1:] != own[order][:-1]]
        rank = np.arange(len(order)) - np.maximum.accumulate(np.where(start, np.arange(len(order)), 0))
        order = order[rank < width]
        k = alive[order]
        seq = np.concatenate([seq[parent[k]], action[k][:, None].astype(np.int8)], axis=1)
        S, R, root, depth = X[order], total[k], owner[k], depth + 1
    return best, best_seq


def rollout_labels(network, S, phase, t, next_S, R, D):
    """Real return of each of the five actions (action, then network policy to termination)."""
    n, alive = len(S), np.nonzero(~D.ravel())[0]
    future = np.zeros(n * 5)
    future[alive] = rollout_returns(network, next_S.reshape(-1, 5, N_STATE)[alive], np.repeat(phase, 5, axis=0)[alive],
                                    np.repeat(t + 1, 5)[alive], np.tile(np.arange(5), n)[alive])[0]
    return R + future.reshape(n, 5)


def add_expert_episodes(network, buffer, n, width):
    S, phase = np.zeros((n, 5, N_STATE)), np.zeros((n, 4))
    t, a = np.zeros(n, np.int64), np.zeros(n, np.int64)
    reset_batch(S, phase, t, a, np.ones(n, np.bool_))
    policy_return = rollout_returns(network, S, phase, t, a)[0]
    best, seq = beam_search(network, S, phase, t, width)
    k = np.nonzero(best > policy_return + 0.004)[0]          # only initial states where search beat the policy
    S, phase, t, a, togo, seq = S[k], phase[k], t[k], a[k], best[k], seq[k]
    depth = 0
    while len(S):
        m, i = len(S), np.arange(len(S))
        O, X, NO = np.empty((m, OBS_DIM), np.float32), np.empty((m, 5, 5, N_STATE)), np.empty((m, 5, OBS_DIM), np.float32)
        R, D = np.empty((m, 5)), np.empty((m, 5), np.bool_)
        observe_batch(S, phase, t, a, O)
        expand_batch(S, phase, t, X, NO, R, D)
        returns = rollout_labels(network, S, phase, t, X, R, D)
        a = seq[:, depth].astype(np.int64)
        returns[i, a] = np.maximum(returns[i, a], togo)      # correct with the return achieved by search
        buffer.add(obs=O, returns=returns)
        keep = ~D[i, a]
        S, togo, t = X[i, a][keep], (togo - R[i, a])[keep], t[keep] + 1
        phase, seq, a, depth = phase[keep], seq[keep], a[keep], depth + 1


def _regret_focused_update(agent, buffer, device):
    pool = buffer.sample(4096, device)
    with torch.no_grad():
        chosen = agent.q_network(pool["obs"]).argmax(dim=1, keepdim=True)
        regret = pool["returns"].max(dim=1)[0] - pool["returns"].gather(1, chosen)[:, 0]
    k = torch.cat([regret.topk(384)[1], torch.randint(0, 4096, (640,), device=device)])
    return agent.update_rollout({name: value[k] for name, value in pool.items()})


def train_stage3(weights, log, device, iters=STAGE3_ITERS, n_envs=STAGE2_ENVS,
                 valid_seeds=STAGE3_VALID_SEEDS, expert_starts=EXPERT_STARTS):
    agent = _fresh_agent(device, weights, ema_tau=0.0005, lr=3e-4)
    envs = ParallelMerge(n_envs, [0.0, 0.0, 0.02, 0.1])
    buffer = FullActionReplayBuffer(n_envs * 1500, obs=(OBS_DIM,), returns=(5,))

    log.new_selection(valid_seeds)                      # select again on a larger validation set
    log.validate(agent, 3, 0, float("nan"))
    loss = float("nan")
    for it in range(1, iters + 1):
        agent.set_progress(it / iters)
        envs.expand()
        returns = rollout_labels(agent.ema_q_network, envs.S, envs.phase, envs.t, envs.next_S, envs.R, envs.D)
        buffer.add(obs=envs.O, returns=returns)

        first = envs.t == 0
        if first.any():                                 # restart list: initial states where the policy loses >= 0.03
            regret = returns.max(axis=1) - returns[envs.ids, greedy(agent.ema_q_network, envs.O)]
            envs.add_hard(envs.S0[first & (regret > 0.03)])
        use_expert = np.random.random(n_envs) < 0.5
        envs.advance(np.where(use_expert, returns.argmax(axis=1), greedy(agent.q_network, envs.O)))

        if it % EXPERT_EVERY == 1:
            add_expert_episodes(agent.ema_q_network, buffer, expert_starts, BEAM_WIDTH)
        if it > 60:
            for _ in range(UPDATES_PER_ITER):
                loss = _regret_focused_update(agent, buffer, device)
        if it % EVAL_EVERY == 0:
            log.validate(agent, 3, it, loss)
    return agent


# ---------------------------------------------------------------------------
# Stage 4: failure mining
# ---------------------------------------------------------------------------

def mine_failures(network, batches=MINE_BATCHES, batch=MINE_BATCH):
    """Drive the current policy from random initial states and collect the failing ones."""
    found = []
    for _ in range(batches):
        S, phase = np.zeros((batch, 5, N_STATE)), np.zeros((batch, 4))
        t, a = np.zeros(batch, np.int64), np.zeros(batch, np.int64)
        reset_batch(S, phase, t, a, np.ones(batch, np.bool_))
        G, _, C = rollout_returns(network, S, phase, t, a)
        found.append(S[(C > 0) | (G < HARD_RETURN)])
    return np.concatenate(found)


def perturb(S):
    """New initial states near failing ones (kept inside the original initial distribution)."""
    S = S.copy()
    n = len(S)
    for i, (p, v) in enumerate([(90., 29.), (70., 31.), (5., 31.5)], start=1):
        S[:, i, 0] = np.clip(S[:, i, 0] + np.random.uniform(-0.3, 0.3, n), p - 5, p + 5)
        S[:, i, 3] = np.clip(S[:, i, 3] + np.random.uniform(-0.1, 0.1, n), v - 1, v + 1)
        S[:, i, 6] = S[:, i, 3]
        S[:, i, 7] = ((S[:, i, 0] + S[:, i, 1]) * np.pi) % 1.0
    return S


def train_stage4(weights, log, device, rounds=STAGE4_ROUNDS, iters=STAGE4_ITERS, n_envs=STAGE2_ENVS,
                 valid_seeds=STAGE4_VALID_SEEDS, mine_batches=MINE_BATCHES, mine_batch=MINE_BATCH,
                 expert_starts=EXPERT_STARTS):
    agent = _fresh_agent(device, weights, ema_tau=0.001, lr=1.5e-4)
    envs = ParallelMerge(n_envs, [0.0, 0.0, 0.02, 0.1], hard_start_prob=STAGE4_HARD_START_PROB)
    buffer = FullActionReplayBuffer(n_envs * 1500, obs=(OBS_DIM,), returns=(5,))
    log.new_selection(valid_seeds)
    log.validate(agent, 4, 0, float("nan"))

    total = rounds * iters
    for it in range(1, total + 1):
        agent.set_progress(it / total)
        if it % iters == 1:
            failures = mine_failures(agent.ema_q_network, mine_batches, mine_batch)
            print(f"[failure mining] {len(failures)} failures out of {mine_batches * mine_batch:,} initial states", flush=True)
            if len(failures):
                envs.add_hard(failures)
                for _ in range(max(1, 1500 // len(failures))):
                    envs.add_hard(perturb(failures))
        envs.expand()
        returns = rollout_labels(agent.ema_q_network, envs.S, envs.phase, envs.t, envs.next_S, envs.R, envs.D)
        buffer.add(obs=envs.O, returns=returns)
        use_expert = np.random.random(n_envs) < 0.5
        envs.advance(np.where(use_expert, returns.argmax(axis=1), greedy(agent.q_network, envs.O)))
        if it % EXPERT_EVERY == 1:
            add_expert_episodes(agent.ema_q_network, buffer, expert_starts, BEAM_WIDTH)
        if it > 300:
            for _ in range(UPDATES_PER_ITER):
                loss = _regret_focused_update(agent, buffer, device)
            # As in the submitted notebook, validation in Stage 4 runs only after the 300-iteration warm-up.
            if it % EVAL_EVERY == 0:
                log.validate(agent, 4, it, loss)
    return agent


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def plot_learning_curve(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.array(history["minutes"]); y = np.array(history["valid_return"]); s = np.array(history["stage"])
    fig, axis = plt.subplots(figsize=(8, 4))
    for stage, label in ((1, "Stage 1: full-action Double DQN"), (2, "Stage 2: rollout policy iteration"),
                         (3, "Stage 3: search expert iteration"), (4, "Stage 4: failure mining")):
        if (s == stage).any():
            axis.plot(x[s == stage], y[s == stage], marker="o", markersize=3, label=label)
    axis.set_xlabel("training time [min]"); axis.set_ylabel("validation return")
    axis.set_ylim(max(14.8, y.min() - 0.02), y.max() + 0.02)
    axis.grid(alpha=0.3); axis.legend(); plt.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run(out_dir, device, smoke=False):
    os.makedirs(out_dir, exist_ok=True)
    path = lambda name: os.path.join(out_dir, name)  # noqa: E731

    # Smoke mode only shrinks iteration counts and batch sizes so the pipeline can be checked quickly.
    s1 = dict(iters=EVAL_EVERY, n_envs=64) if smoke else {}
    s2 = dict(iters=EVAL_EVERY, n_envs=32) if smoke else {}
    s3 = dict(iters=EVAL_EVERY, n_envs=32, valid_seeds=range(1_000_000, 1_000_200), expert_starts=16) if smoke else {}
    s4 = dict(rounds=1, iters=2 * EVAL_EVERY, n_envs=32, valid_seeds=range(1_000_000, 1_000_200),
              mine_batches=1, mine_batch=500, expert_starts=16) if smoke else {}

    check_env_config()
    verify_simulator()                       # always check simulator parity before training

    set_seed(TRAIN_SEED)
    seed_numba(TRAIN_SEED)                   # parallel sampling means results can still differ slightly between runs
    log = TrainingLog(out_dir, range(1_000_000, 1_000_200) if smoke else VALID_SEEDS)
    agent = DQNAgent(OBS_DIM, ACTION_DIM, device, **DQN_CONFIG)

    if os.path.exists(path("Stage2.pt")):
        saved = torch.load(path("Stage2.pt"), map_location="cpu", weights_only=True)
        log.history = saved["history"]
        print("[Stage 1-2] Loaded Stage2.pt and skipped. Saved history:")
        log.print_history()
    else:
        if os.path.exists(path("Stage1.pt")):
            agent.ema_q_network.load_state_dict(torch.load(path("Stage1.pt"), map_location=device, weights_only=True))
            print("[Stage 1] Loaded Stage1.pt and skipped.")
        else:
            train_stage1(agent, log, device, **s1)
            torch.save(agent.ema_q_network.state_dict(), path("Stage1.pt"))
        train_stage2(agent, log, device, **s2)
        saved = {"weights": torch.load(log.best_path, map_location="cpu", weights_only=True), "history": log.history}
        torch.save(saved, path("Stage2.pt"))

    if os.path.exists(path("Stage3.pt")):
        n_old = len(log.history["iter"])
        saved = torch.load(path("Stage3.pt"), map_location="cpu", weights_only=True)
        log.history = saved["history"]
        print("[Stage 3] Loaded Stage3.pt and skipped. Saved history:")
        log.print_history(n_old)
    else:
        train_stage3(saved["weights"], log, device, **s3)
        saved = {"weights": torch.load(log.best_path, map_location="cpu", weights_only=True), "history": log.history}
        torch.save(saved, path("Stage3.pt"))

    train_stage4(saved["weights"], log, device, **s4)
    print(f"\n[Training Finished] best valid return: {log.best_return:.4f}  ->  {log.best_path}")
    plot_learning_curve(log.history, path("learning_curve.png"))
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="highway_runs", help="directory for checkpoints and the learning curve")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="tiny run that only checks the pipeline end to end")
    args = parser.parse_args()
    run(args.out_dir, args.device, smoke=args.smoke)


if __name__ == "__main__":
    main()
