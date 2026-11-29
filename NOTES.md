# Notes

## Where things stand (2026-11-29)

The project folder is set up: README with the spec and plan, `pyproject.toml` with the
dependency list, and an empty package layout. No code has been written yet.

Decisions so far:

- Pure Python, no Unity. A simple 2D version of the field.
- PPO written from scratch in PyTorch (the same family of algorithm ML-Agents used in 2018).
- The first game is called **Recall** (was "Dog and Master"). The cylinder is the **owner**.
- I write the code. Claude explains each concept first, reviews, and helps debug.

## Next steps

### 1. Install the Python tooling

This machine has Python 3.12 but no `pip` and no way to create a virtual environment.
Install `uv` (goes into the home folder, no administrator rights needed):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in this folder:

```bash
uv sync --extra dev
```

That creates `.venv/` and installs PyTorch, Gymnasium, NumPy, Matplotlib, pytest, Jupyter
and Stable-Baselines3.

### 2. First piece to write: the Recall field

In `src/recall_fetch/envs/`, a class that:

- holds the dog's position and heading on the 30 x 30 field
- moves it for each of the three actions (turn left, turn right, move forward)
- reports when the dog has left the field

Before writing it: ask Claude to explain how a Gymnasium environment is structured
(`reset`, `step`, observation space, action space).

Reference values from the 2018 code (see `notebooks/2018-paper.pdf`, appendix; kept locally, not in the repo):

- field radius 15 (so x and z run from -15 to 15)
- turning: 100 degrees per second; moving forward: 5 units per second
- spawn positions are random, at least 2 units inside the edge, and the owner spawns at
  least 2 units from the dog

### 3. After that

Ray perception (20 rays, 180 degrees, length 30), then rewards and episode endings, then
the Fetch variant. The full plan is in the README.

## Things to remember

- Reinforcement learning fails quietly: a bug usually shows up as "the agent doesn't
  learn", not as a crash. That is why phase 3 (training with an existing PPO library)
  comes before writing my own.
- "Recall" here is the dog-training term, not the ML metric. Say so once in the write-up.
- Mention in the write-up that Recall was "Dog and Master" in the 2018 paper.
