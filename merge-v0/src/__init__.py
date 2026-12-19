"""merge-v0 source code, split by function from merge-v0.ipynb.

model.py      Dueling residual Q-network with merge-specific features
agent.py      DQN agent, full-action replay buffer, hyperparameters
simulator.py  Observation wrapper for the original environment + Numba training simulator
train.py      Four-stage training pipeline
evaluate.py   Evaluation in the original environment (public seeds, held-out test, GIFs)
"""
