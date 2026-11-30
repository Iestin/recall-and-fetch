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

## Code conventions

- Public functions, classes and methods get a Google-style docstring, and their parameters and
  return values get type hints. The hints say what type things are; the docstring says what
  they mean:

  ```python
  def save_episode_gif(frames: list[Field], path: str, fps: int = 20) -> None:
      """Save a list of Field snapshots as an animated GIF.

      Args:
          frames: The field at each step, in order.
          path: Where to write the GIF; missing folders are created.
          fps: Frames per second, i.e. how fast the GIF plays.
      """
  ```

- Fixed values are named constants in capitals at the top of the file (`TURN_SPEED`,
  `SECONDS_PER_STEP`), not numbers written inline.
- Names are descriptive: a reader should understand a name without needing a comment or
  field-specific jargon (`SECONDS_PER_STEP`, not `DT`).
- Documentation matters, but no comment just for the sake of having one. Docstrings say what
  a function is for and what its arguments mean. Other comments only where they add something
  the code can't say itself, mostly *why* something is set up the way it is.
- Exception: the step-by-step comments on the Matplotlib calls in `render.py` stay for now, as
  learning notes.
- Comments don't say where values came from. The history of the 2018 project belongs in the
  README and these notes.
- Generated output (renders, logs, saved models) goes in `runs/`, which git ignores. Images
  chosen for the README or write-up get copied to `docs/media/` and committed.
- Visuals must work without color, for color-blind viewers: every object type gets its own
  shape, and colors come from the Okabe-Ito palette. Current shapes: dog = dart pointing
  along its heading, owner = star, trail = dashed line. Planned: ball = small circle,
  squirrel = diamond, tree = hatched circle at its real size.

## Scenarios (after the reproduction)

The 2018 comparison only works on the original games, so plain Recall and Fetch stay the
baseline. These come after phase 5 in the README plan.

### Decided

- **Trees** block both movement and line of sight. The rays stop at them.
- **Squirrels** run off when chased. A squirrel that reaches a tree is removed.
- **Chasing** means the dog is actively moving toward the squirrel.
- **The dog is rewarded** a little for chasing and more for catching, but reaching the owner is
  always worth the most.
- **Squirrel behavior** comes in two stages: first scripted rules (run from the dog, toward
  the nearest tree), then a second learning agent. Its rewards: positive for reaching a tree
  or leaving the field, a small penalty for each step it's being chased, a bigger penalty for
  being caught.

### Things to watch

- **Reward farming:** because chasing pays every step, the dog could learn to chase without
  ever catching. Squirrels escaping and being removed limits this; if a squirrel could ever
  not escape, the problem comes back.
- **Two learning agents** keep changing the problem for each other, so training can cycle or
  stall. Multi-agent environments usually use PettingZoo rather than Gymnasium, and
  Stable-Baselines3 doesn't support them directly.

### Open questions

- Trees: circles or squares? How many? Placed randomly each episode, or fixed maps?
- What happens when a squirrel is caught: removed, or does the episode end?
- The actual reward values for chasing, catching and the squirrel's own rewards.

### Prepare now

- The rays should report what type of object they hit, from a list of types, so adding trees
  and squirrels later doesn't mean rewriting the sight code.
- `Field` should be able to hold more objects (a list of trees, squirrels) next to the dog and
  owner.

## Things to remember

- Reinforcement learning fails quietly: a bug usually shows up as "the agent doesn't
  learn", not as a crash. That is why phase 3 (training with an existing PPO library)
  comes before writing my own.
- "Recall" here is the dog-training term, not the ML metric. Say so once in the write-up.
- Mention in the write-up that Recall was "Dog and Master" in the 2018 paper.
