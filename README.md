# Highway RL Challenge

**Full-action reinforcement learning for collision-aware highway merging**  
Automotive AI Systems · Ajou University · 2026

A three-person course project on autonomous driving in `highway-env`. I was responsible for **merge-v0**, from reward analysis and simulator implementation to policy training and held-out evaluation.

<p align="center">
  <img src="assets/merge_demo.gif" width="640" alt="Trained policy driving through the highway merge simulation">
</p>

## Results

| Evaluation | Mean return | Mean steps | Collisions |
|---|---:|---:|---:|
| Course leaderboard (50 private seeds) | **14.959 — 1st place** | — | — |
| Held-out original-environment test (500 seeds) | **14.9552** | **17.00** | **0 / 500** |
| Public notebook evaluation (5 seeds) | 15.038 | 17.0 | — |

The held-out test uses seeds 2,000,000–2,000,499. Return standard deviation was 0.4453; the lowest return was 14.0308. Across ten groups of 50 seeds, average returns ranged from 14.819 to 15.042. Zero observed collisions is not a guarantee of zero collisions on unseen seeds.

The final course leaderboard uses 50 private seeds; my local evaluations used separate seed sets.

### Official team results

| Environment | Result | Rank | Contribution |
|---|---|---:|---|
| Highway-v0 | Mean return 39.130 | 1st | Teammate |
| **Merge-v0** | **Mean return 14.959** | **1st** | **My work** |
| Roundabout-v1 | 100% success; 10.54 mean steps on successful episodes | 2nd | Teammate |
| **Overall** | **96 points** | **1st of 6 teams** | Team result |

![Team 5 course leaderboard results](assets/leaderboard-team5-redacted.png)

*Course leaderboard · Team 5 · December 2026*

## My approach

The initial DQN variants plateaued in the 14.8 range. Examining the reward and termination structure showed that a higher instantaneous speed reward could reduce total return by ending an episode earlier. The objective was therefore to learn a policy that balances progress, merging traffic and collision avoidance across the complete episode.

Rather than relying only on one sampled action per state, I implemented a training simulator and evaluated the consequences of all five discrete actions.

| Stage | Method |
|---|---|
| 1 | Full-action Double DQN with a residual dueling Q-network |
| 2 | Rollout policy iteration with return targets and regret loss |
| 3 | Search expert iteration using value-guided beam search |
| 4 | Failure mining with targeted resampling of difficult initial states |

Observations contain 35 values: vehicle kinematics, previous action, elapsed steps and an estimated lane-change decision phase. The network constructs additional relative-distance and timing features and learns residual Q-values.

### Simulator validation

The Numba simulator is used for **training data generation only**. The notebook verifies it against the original environment using identical seeds and actions.

| Metric | Result |
|---|---:|
| Episodes / steps | 60 / 795 |
| Collision episodes included | 28 |
| Maximum observation error | 1.2 × 10⁻⁵ |
| Maximum reward error | 2.2 × 10⁻¹⁶ |
| Termination check | All matched |

During evaluation, the original environment is used with the permitted observation wrapper. Actions are selected by the trained network's greedy Q-value policy; the simulator, rollout search and beam search are not used at inference time.

### Experiment history

![Experiment history across M-000 to M-021](assets/merge_experiments.png)

I tracked the return throughout development as I changed the training setup and evaluation seeds.

![Validation learning curves](assets/merge_learning_curve.png)

The validation set size varies across training stages.

## Repository contents

- [merge-v0 notebook](merge-v0/merge-v0.ipynb): training and evaluation workflow with experiment results.
- [merge-v0 checkpoint](merge-v0/merge-v0.pt): final submitted model weights.
- [merge-v0 source code](merge-v0/src): the training and evaluation pipeline as Python modules.
  - [`model.py`](merge-v0/src/model.py): residual dueling Q-network and merge-specific features
  - [`agent.py`](merge-v0/src/agent.py): DQN agent, full-action replay buffer and hyperparameters
  - [`simulator.py`](merge-v0/src/simulator.py): observation wrapper, Numba training simulator and parity check
  - [`train.py`](merge-v0/src/train.py): four-stage training pipeline
  - [`evaluate.py`](merge-v0/src/evaluate.py): evaluation in the original environment (public seeds, held-out test, GIFs)
- [Detailed development notes (Korean)](docs/technical-notes-ko.md): experiments, unsuccessful approaches and technical lessons.
- [Reproduction guide](docs/reproduction.md): setup, evaluation and optional training.

## Project context

Our team divided the HighwayEnv challenge into three environments. I focused on `merge-v0`; my teammates worked on `highway-v0` and `roundabout-v1`. I used the course DQN scaffold as a starting point for my training pipeline.

**Tools:** Python · PyTorch · Gymnasium · HighwayEnv · Numba · NumPy · Matplotlib
