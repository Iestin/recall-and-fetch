# Notes

## Where things stand (2026-11-30)

Recall and Fetch both work, and Stable-Baselines3's PPO learns both. README plan phases 1 to
3 are done.

Results: SB3 PPO, sampled actions, 1,000 episodes on layouts training never started from
(`scripts/evaluate.py`).

| Task completed | Random | 500k steps, 5 seeds: mean (worst to best) | 2M steps, seed 0 |
| --- | --- | --- | --- |
| Recall | 6.5% | 100% (seed 0) | n/a |
| Fetch, pickup action | 0.1% | 83.4% (72.7% to 93.4%) | 98.5% |
| Fetch, auto-pickup | 0% | 89.5% (76.7% to 98.6%) | 99.0% |

Findings:

- **Results vary a lot by seed.** One run made the pickup action look better; five seeds show no
  real difference. Use several seeds before claiming a difference.
- **Fetch's main failure at 500k is a shortcut:** going to the owner without the ball (-0.5,
  episode over fast). At 2M steps it's under 0.5%.

Working style:

- Small steps. I'm involved in every one: Claude explains first, then reviews or writes.
- Pure Python, no Unity. PPO will be written from scratch in PyTorch.
- Recall was "Dog and Master" in 2018. The cylinder is the **owner**.

## Fetch decisions

- **Pickup is an action** (`PICK_UP_BALL`, 4 actions), not automatic, so Fetch differs more from
  Recall. `FetchEnv(pickup_action=False)` gives 2018's auto-pickup (3 actions) for a fair 2018
  comparison.
- The dog gets a **"has ball" input**: rays can't see a carried ball, so without it the dog
  couldn't tell "I have it" from "it's behind me". Observation = 20 rays x 4 slots + 1 = 81.
- **Ball radius 0.5**, smaller than the owner, so it's often between rays. Realistic, and harder.
- The ball spawns 2+ units from the dog and owner, after them, so Recall's seeds keep their
  layouts. Recall has no ball (`Field.ball` is `None`).

## Common commands

```bash
uv run pytest                                                 # all tests
uv run python scripts/train_sb3.py --game fetch               # train SB3's PPO (--steps, --seed, --auto-pickup)
uv run python scripts/record_episode.py --game fetch          # GIF (--model, --seed, --rays)
uv run python scripts/evaluate.py --game fetch --model ...    # score models over 1,000 episodes
uv run tensorboard --logdir runs/tensorboard                  # live training graphs, port 6006
```

## Next steps

1. **Our own PPO** (phase 4): explain the math first, test on CartPole.
2. Reproduce the 2018 curves, then the write-up, then the scenarios.

Open questions:

- The 2018 paper's appendix (kept locally, not in the repo) should confirm the owner's size
  and which objects the rays detected.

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
  along its heading, owner = star, ball = outlined circle, trail = dashed line, rays = solid
  (hit) or dotted (nothing). Planned: squirrel = diamond, tree = hatched circle at its real size.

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
