"""Run one Recall episode with a dog that picks random actions, and save it as a GIF.

Run from the project folder with:
    uv run python scripts/random_episode.py
"""

import copy
import math

import numpy as np

from recall_fetch.envs.field import Field
from recall_fetch.envs.rays import RAY_COUNT
from recall_fetch.envs.recall import observe, step_reward
from recall_fetch.envs.render import save_episode_gif

SEED = 1
MAX_STEPS = 200
AGENT_LABEL = "random agent"
OUTPUT = "runs/renders/random_episode.gif"
SHOW_RAYS = False


def frame_stats(field: Field, steps: int, total_reward: float) -> dict[str, str]:
    """Format the stats shown under one frame of the GIF.

    Args:
        field: The field at this frame.
        steps: Steps taken so far.
        total_reward: Sum of the rewards so far.

    Returns:
        Stat names mapped to their values as text.
    """
    distance = math.hypot(field.dog.x - field.owner.x, field.dog.y - field.owner.y)
    return {
        "steps": str(steps),
        "total reward": f"{total_reward:.4f}",
        "distance to owner": f"{distance:.1f}",
    }


def main() -> None:
    """Run one random episode, print how it ended, and save it as a GIF."""
    rng = np.random.default_rng(SEED)
    field = Field()
    field.spawn(rng)

    total_reward = 0.0

    # Field changes in place, so each frame must be a separate copy.
    # Appending field itself would record the same object every time.
    frames = [copy.deepcopy(field)]
    stats = [frame_stats(field, 0, total_reward)]
    rays = [observe(field).reshape(RAY_COUNT, -1)]

    for step in range(1, MAX_STEPS + 1):
        # integers(0, 3) picks 0, 1 or 2: the upper bound is excluded.
        action = rng.integers(0, 3)
        field.movement(action)
        total_reward += step_reward(field)

        frames.append(copy.deepcopy(field))
        stats.append(frame_stats(field, step, total_reward))
        rays.append(observe(field).reshape(RAY_COUNT, -1))

        if field.is_outside() or field.reached_owner():
            break

    if field.reached_owner():
        ending = "reached the owner"
    elif field.is_outside():
        ending = "walked off the field"
    else:
        ending = "hit the step limit"
    stats[-1]["outcome"] = ending

    print(f"{len(frames) - 1} steps, total reward {total_reward:.4f}, {ending}")

    save_episode_gif(
        frames,
        OUTPUT,
        title=f"{AGENT_LABEL} (seed {SEED})",
        stats=stats,
        ray_readings=rays if SHOW_RAYS else None,
    )
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
