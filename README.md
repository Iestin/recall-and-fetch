# Recall and Fetch

A rebuild of my 2018 senior project ("A Study on Machine Learning in Unity"), this time in
pure Python with the PPO reinforcement-learning algorithm written from scratch in PyTorch.

Two games, both on a 30 x 30 field with no walls:

- **Recall**: the dog (agent) learns to go to its owner. Called "Dog and Master" in the 2018 paper.
- **Fetch**: the dog learns to pick up a ball first, then go to its owner.

The name "Recall" is the dog-training term for coming when called, not the ML metric.

## Spec, from the 2018 paper

| | Recall | Fetch |
| --- | --- | --- |
| Actions | turn left, turn right, move forward | same |
| Sight | 20 rays across 180 degrees, length 30 | same |
| Reach the owner | +1, episode ends | +20 with the ball, -0.5 without; episode ends |
| Pick up the ball | n/a | +2 |
| Leave the field | -1, episode ends | -5, episode ends |
| Every step | -1 / max steps | same |
| Max steps per episode | 5,000 | 5,000 |

2018 training runs to reproduce: Recall at 500k steps, Fetch at 500k and 2M steps.
Graphs to reproduce: cumulative reward, entropy, episode length.

## Plan

1. Setup: Python, PyTorch, Gymnasium.
2. Build the Recall and Fetch environments (`src/recall_fetch/envs/`).
3. Sanity check: train with Stable-Baselines3's PPO to prove the environments are learnable.
4. Write PPO from scratch (`src/recall_fetch/ppo/`), tested on CartPole first.
5. Reproduce the 2018 runs and compare the curves.
6. Write-up and a replay of the trained agent.
7. Beyond 2018: new scenarios on top of Recall and Fetch.
   - **Trees** that block both movement and line of sight.
   - **Squirrels** as distractions: chasing and catching one pays the dog, but less than
     reaching its owner. Can the dog learn to resist a smaller, closer reward for a bigger one?
   - The squirrel starts with scripted behavior, then becomes a second learning agent that is
     rewarded for escaping.

## Layout

- `src/recall_fetch/envs/` - the two games
- `src/recall_fetch/ppo/` - the algorithm
- `src/recall_fetch/recording.py`, `progress.py` - recording episodes and training snapshots
- `scripts/` - training and GIF scripts
- `tests/` - unit tests
- `notebooks/` - exploration and charts
- `runs/` - training logs and saved models (not committed)
