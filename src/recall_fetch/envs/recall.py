"""The rules of the Recall game: the dog has to reach its owner."""

import math

import gymnasium as gym
import numpy as np

from .field import OWNER_RADIUS, Field
from .rays import RAY_COUNT, Target, cast_rays

# The kinds of object the dog's rays can tell apart in Recall. A kind's
# position in this list is its slot in every ray's reading, so the order must
# never change once a model has been trained on it.
DETECTABLE_KINDS = ["owner"]
OWNER_KIND = DETECTABLE_KINDS.index("owner")

MAX_STEPS_PER_EPISODE = 5000

# Every step costs a little, so a direct route scores higher than a wandering
# one. Spread over the step limit it adds up to at most -1, so it can never
# outweigh the reward for reaching the owner.
STEP_PENALTY = -1.0 / MAX_STEPS_PER_EPISODE

REACH_REWARD = 1.0
LEAVE_PENALTY = -1.0


def step_reward(field: Field) -> float:
    """Return the reward for the step that just happened.

    Every step gets STEP_PENALTY. A step that reaches the owner also gets
    REACH_REWARD, and a step that leaves the field also gets LEAVE_PENALTY.

    Args:
        field: The field after the step's action was applied.

    Returns:
        The reward for that one step.
    """
    reward = STEP_PENALTY
    if field.reached_owner():
        reward += REACH_REWARD
    elif field.is_outside():
        reward += LEAVE_PENALTY
    return reward


def observe(field: Field) -> np.ndarray:
    """Return what the dog sees: every ray's reading, joined into one list.

    Args:
        field: The current field.

    Returns:
        A flat array of RAY_COUNT * (len(DETECTABLE_KINDS) + 2) numbers. See
        cast_rays for the layout of each ray's part.
    """
    targets = [Target(OWNER_KIND, (field.owner.x, field.owner.y), OWNER_RADIUS)]
    readings = cast_rays(
        (field.dog.x, field.dog.y), field.dog.heading, targets, len(DETECTABLE_KINDS)
    )
    return readings.flatten()


class RecallEnv(gym.Env):
    """The Recall game as a Gymnasium environment.

    Each episode, the dog and owner spawn at random. The dog sees through its
    rays, picks one of three actions per step, and the episode ends when it
    reaches the owner or leaves the field (terminated), or when it runs out of
    steps (truncated).

    Attributes:
        field: The current field. Created by reset().
        steps: Steps taken in the current episode.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self, render_mode: str | None = None, max_steps: int = MAX_STEPS_PER_EPISODE
    ) -> None:
        """Create the environment.

        Args:
            render_mode: "rgb_array" to let render() return pictures, or None.
            max_steps: Steps before an episode is cut off (truncated).
        """
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.action_space = gym.spaces.Discrete(3)
        slots_per_ray = len(DETECTABLE_KINDS) + 2
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(RAY_COUNT * slots_per_ray,), dtype=np.float32
        )

        self.field = Field()
        self.steps = 0

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Start a new episode with a freshly spawned field.

        Args:
            seed: Seeds the environment's random generator, so the same seed
                gives the same sequence of layouts. None keeps the current
                generator.
            options: Unused; part of the Gymnasium interface.

        Returns:
            The first observation, and an info dict (see step()).
        """
        # Gymnasium's reset() sets up self.np_random from the seed. Spawning
        # draws from it, so episodes are repeatable from their seed.
        super().reset(seed=seed)

        self.field = Field()
        self.field.spawn(self.np_random)
        self.steps = 0

        return observe(self.field), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one action and advance the game by one step.

        Args:
            action: TURN_LEFT, TURN_RIGHT or MOVE_FORWARD.

        Returns:
            The observation after the step, the step's reward, whether the
            episode ended by the game's rules (terminated), whether it was cut
            off by the step limit (truncated), and an info dict.
        """
        # Training libraries pass actions as NumPy integers; int() turns them
        # into the plain ints Field.movement compares against.
        self.field.movement(int(action))
        self.steps += 1

        reward = step_reward(self.field)
        terminated = self.field.reached_owner() or self.field.is_outside()

        # A cut-off episode isn't over by the game's rules, so it's reported
        # as truncated, not terminated. Learning treats the two differently:
        # after a termination nothing more can happen, after a truncation the
        # dog simply stopped being watched.
        truncated = not terminated and self.steps >= self.max_steps

        return observe(self.field), reward, terminated, truncated, self._info()

    def ray_readings(self) -> np.ndarray:
        """Return what each of the dog's rays sees now, shaped (RAY_COUNT, slots)."""
        return observe(self.field).reshape(RAY_COUNT, -1)

    def render(self) -> np.ndarray | None:
        """Return a picture of the current field if render_mode is "rgb_array".

        Returns:
            An array of shape (height, width, 3), or None when render_mode is
            None.
        """
        if self.render_mode != "rgb_array":
            return None

        # Imported here so that training, which never renders, doesn't load
        # Matplotlib.
        from .render import field_to_array

        return field_to_array(self.field)

    def _info(self) -> dict:
        """Return extra details about the current state, for logging and debugging."""
        distance = math.hypot(
            self.field.dog.x - self.field.owner.x, self.field.dog.y - self.field.owner.y
        )
        return {
            "steps": self.steps,
            "distance_to_owner": distance,
            "reached_owner": self.field.reached_owner(),
            "left_field": self.field.is_outside(),
        }
