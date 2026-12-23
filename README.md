# State compression for RL

How much of what a robot senses can you throw away before it stops learning? This was my senior project at UTRGV, in spring 2024. An autoencoder squeezes the 27 numbers that describe [MuJoCo's Ant](https://gymnasium.farama.org/environments/mujoco/ant/) into fewer, and a PPO agent has to learn from what's left.

## How it works

1. `Encoder/AE.py` trains a linear autoencoder for each size, from 26 numbers down to 1, on recorded Ant observations.
2. `custom/envs/ant2_v4.py` is Gym's Ant with the encoder built in. Pass `squeezer=True` and `numFeatures=8`, and the agent only ever sees those 8 numbers.
3. I trained one PPO agent at each size with Stable-Baselines3 (`trainAntAll.py`) and compared their scores.

## Results

<img src="Encoder/MSE_losses_vs_dimensions.png" width="440" alt="The autoencoder's error falls from 0.70 with one number to 0.0005 with 26">

| Numbers the agent sees | Autoencoder error (MSE) | PPO reward | Steps per episode |
|---:|---:|---:|---:|
| 27 (no autoencoder) | | 1286 | 1199 |
| 26 | 0.0005 | 713 | 822 |
| 24 | 0.0023 | 684 | 940 |
| 22 | 0.0053 | 590 | 641 |
| 20 | 0.010 | 853 | 944 |
| 18 | 0.018 | 498 | 751 |
| 16 | 0.028 | 475 | 758 |
| 14 | 0.046 | 440 | 714 |
| 12 | 0.071 | 422 | 749 |
| 10 | 0.127 | 452 | 750 |
| 8 | 0.196 | 594 | 881 |
| 6 | 0.287 | 680 | 921 |
| 4 | 0.397 | 859 | 996 |
| 2 | 0.540 | 863 | 974 |
| 1 | 0.704 | 903 | 1000 |

Reward and steps are averages over the last 20 points of each log in `ppo_ant_tensorboard/`, after 1 million training steps. There is one run per size, so small differences don't mean much.

- The autoencoder's error stays under 0.05 down to 14 numbers, then climbs fast.
- No agent on a compressed state matched the one that saw everything. That run had no 1,000-step limit on its episodes, but it also scored higher per step (1.07, against 0.92 for the best of the others).
- The reward is easy to misread. The Ant gets a point for every step it stays upright, and every compressed agent scored less than its number of steps. They were balancing, not walking, which is how the 1-number agent gets to 903.
- I also reran the sweep with that bonus cut to 0.1, for 2 million steps (the `hr0.1` runs and `enc27_1`). Every agent ended under 90 points and most ended below zero, including the one that saw all 27 numbers.

## What else is here

| Path | What it is |
|---|---|
| `models/` | The trained agents |
| `ant_tuner.py`, `ant_tuner2.py` | PPO hyperparameter search with Optuna |
| `CustomKBest/` | A teammate's version, with PCA or k-best features in place of the autoencoder |
| `trainhuman.py`, `Human_Encoder/` | A start on the same idea for the Humanoid |
| `graph.py`, `evaluate.py` | Plot a training log, and watch a trained agent |

Built with Python 3.8, TensorFlow 2.13, Stable-Baselines3 2.2.1 and MuJoCo.
