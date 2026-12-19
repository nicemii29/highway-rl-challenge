"""Evaluate a merge-v0 checkpoint in the original highway-env environment.

Actions come from the trained network's greedy Q-value policy. The Numba simulator,
rollout search and beam search are not used at inference time.

Usage (from the ``merge-v0`` directory):

    python -m src.evaluate --weights merge-v0.pt                # public 5-seed evaluation
    python -m src.evaluate --weights merge-v0.pt --heldout      # 500 held-out seeds
    python -m src.evaluate --weights merge-v0.pt --gif-dir gifs # also save GIFs (needs a display)

Extracted from merge-v0.ipynb (Steps 4.5, 5.2, 6 and 7) without changing its behaviour.
"""

import argparse
import os

import numpy as np
import torch

from .agent import DQN_CONFIG, DQNAgent
from .simulator import ACTION_DIM, ENV_ID, OBS_DIM, make_env

EVAL_SEEDS = [7, 23, 41, 68, 102]              # public example seeds (grading used 50 private seeds)
HELDOUT_SEEDS = range(2_000_000, 2_000_500)    # never used for training or model selection


def load_agent(weight_path, device="cpu"):
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Cannot find {weight_path}.")
    agent = DQNAgent(OBS_DIM, ACTION_DIM, device, **DQN_CONFIG)
    state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    agent.q_network.load_state_dict(state_dict)
    agent.target_q_network.load_state_dict(state_dict)
    agent.train(False)
    agent.epsilon = 0.0
    return agent


@torch.no_grad()  # no gradients or weight updates during evaluation
def evaluate(agent, env, seeds, verbose=True):
    returns = []
    steps = []
    agent.train(False)

    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        done = False
        episode_return = 0.0
        episode_steps = 0

        while not done:
            action = agent.act(obs, sample=False)  # greedy action, no epsilon exploration
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            episode_steps += 1
            done = terminated or truncated

        returns.append(episode_return)
        steps.append(episode_steps)

    result = {
        "mean_return": float(np.mean(returns)),
        "mean_steps": float(np.mean(steps)),
        "returns": returns,
        "steps": steps,
    }
    if verbose:
        print(f"episodes    : {len(seeds)}")
        print(f"mean return : {result['mean_return']:.3f}")
        print(f"mean steps  : {result['mean_steps']:.1f}")
    return result


@torch.no_grad()
def test_heldout(agent, seeds=HELDOUT_SEEDS):
    """500-seed held-out test in the original environment, with collision count."""
    agent.train(False)
    test_env, test_returns, test_steps, crash_seeds = make_env(), [], [], []
    for seed in seeds:
        obs, _ = test_env.reset(seed=seed)
        done, episode_return, n = False, 0.0, 0
        while not done:
            obs, reward, terminated, truncated, info = test_env.step(agent.act(obs, sample=False))
            episode_return += float(reward); n += 1
            done = terminated or truncated
        test_returns.append(episode_return); test_steps.append(n); crash_seeds += [seed] if info["crashed"] else []
    test_env.close()
    print(f"test seeds {len(test_returns)} | return {np.mean(test_returns):.4f} | steps {np.mean(test_steps):.2f} | "
          f"collisions {len(crash_seeds)} {crash_seeds}")
    print(f"std {np.std(test_returns):.4f} | min return {np.min(test_returns):.4f}")
    if len(test_returns) % 50 == 0:
        groups = np.array(test_returns).reshape(-1, 50).mean(axis=1)
        print(f"range of 50-seed group means: {groups.min():.3f} ~ {groups.max():.3f}")
    return {"returns": test_returns, "steps": test_steps, "crash_seeds": crash_seeds}


class SimulationFrameCollector:
    def __init__(self, env):
        self.env = env
        self.frames = []
        self.frames_per_sec = None

    def _capture_frame(self):
        frame = self.env.render()
        if frame is not None:
            self.frames.append(frame)


def record_episode(agent, seed, path, fps=15):
    """Save one greedy episode as a GIF (optional; needs a display, e.g. Xvfb on Linux)."""
    import imageio

    render_env = make_env(ENV_ID, render_mode="rgb_array")
    frame_collector = SimulationFrameCollector(render_env)
    render_env.unwrapped.set_record_video_wrapper(frame_collector)

    try:
        obs, info = render_env.reset(seed=int(seed))
        episode_return, episode_steps, done = 0.0, 0, False
        frame_collector._capture_frame()

        while not done:
            action = agent.act(obs, sample=False)
            obs, reward, terminated, truncated, info = render_env.step(action)
            frame_collector._capture_frame()
            episode_return += float(reward)
            episode_steps += 1
            done = terminated or truncated
    finally:
        render_env.close()

    imageio.mimsave(path, frame_collector.frames, fps=fps, loop=0)
    print(
        f"seed {seed} | return {episode_return:.2f} | "
        f"{episode_steps} steps | {len(frame_collector.frames)} frames"
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=f"{ENV_ID}.pt", help="checkpoint (Q-network state dict)")
    parser.add_argument("--seeds", type=int, nargs="+", default=EVAL_SEEDS, help="evaluation seeds")
    parser.add_argument("--heldout", action="store_true", help="also run the 500-seed held-out test")
    parser.add_argument("--gif-dir", default=None, help="save a GIF per evaluation seed into this directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    agent = load_agent(args.weights, args.device)
    print(f"weight loaded: {args.weights}")

    env = make_env()
    evaluate(agent, env, args.seeds)
    env.close()

    if args.heldout:
        test_heldout(agent)

    if args.gif_dir:
        os.makedirs(args.gif_dir, exist_ok=True)
        for seed in args.seeds:
            record_episode(agent, seed, os.path.join(args.gif_dir, f"{ENV_ID}_seed_{seed}.gif"))


if __name__ == "__main__":
    main()
