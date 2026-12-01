"""The rules of the Fetch game: the dog has to bring the ball to its owner."""

import math

import gymnasium as gym
import numpy as np

from .field import BALL_RADIUS, OWNER_RADIUS, PICK_UP_BALL, Ball, Field
from .rays import RAY_COUNT, Target, cast_rays

# The kinds of object the dog's rays can tell apart in Fetch. A kind's
# position in this list is its slot in every ray's reading, so the order must
# never change once a model has been trained on it.
DETECTABLE_KINDS = ["owner", "ball"]
OWNER_KIND = DETECTABLE_KINDS.index("owner")
BALL_KIND = DETECTABLE_KINDS.index("ball")

MAX_STEPS_PER_EPISODE = 5000

# Every step costs a little, so a direct route scores higher than a wandering
# one. Spread over the step limit it adds up to at most -1.
STEP_PENALTY = -1.0 / MAX_STEPS_PER_EPISODE

PICKUP_REWARD = 2.0
RETURN_WITH_BALL_REWARD = 20.0

# Small, so going to the owner without the ball is a mistake but costs less
# than walking off the field.
RETURN_WITHOUT_BALL_PENALTY = -0.5
LEAVE_PENALTY = -5.0


def step_reward(field: Field, picked_up_this_step: bool) -> float:
    """Return the reward for the step that just happened.

    Args:
        field: The field after the step's action was applied.
        picked_up_this_step: Whether the dog picked up the ball on this step.

    Returns:
        The reward for that one step: STEP_PENALTY, plus PICKUP_REWARD for a
        pickup, plus the reward or penalty for any way the episode ended.
    """
    reward = STEP_PENALTY
    if picked_up_this_step:
        reward += PICKUP_REWARD

    if field.reached_owner():
        reward += RETURN_WITH_BALL_REWARD if field.dog.has_ball else RETURN_WITHOUT_BALL_PENALTY
    elif field.is_outside():
        reward += LEAVE_PENALTY
    return reward


def ray_readings(field: Field) -> np.ndarray:
    """Return what each of the dog's rays sees.

    A carried ball is with the dog, not out on the field, so the rays don't
    see it.

    Args:
        field: The current field.

    Returns:
        An array of shape (RAY_COUNT, len(DETECTABLE_KINDS) + 2); see
        cast_rays for the layout of each row.
    """
    targets = [Target(OWNER_KIND, (field.owner.x, field.owner.y), OWNER_RADIUS)]
    if not field.dog.has_ball:
        targets.append(Target(BALL_KIND, (field.ball.x, field.ball.y), BALL_RADIUS))
    return cast_rays(
        (field.dog.x, field.dog.y), field.dog.heading, targets, len(DETECTABLE_KINDS)
    )


def observe(field: Field) -> np.ndarray:
    """Return what the dog knows: its rays, plus whether it has the ball.

    The extra number is needed because once the ball is carried the rays
    can't see it, and without it a dog that sees no ball couldn't tell "I'm
    carrying it" from "it's behind me".

    Args:
        field: The current field.

    Returns:
        A flat array: every ray's reading joined end to end, then 1.0 if the
        dog has the ball, else 0.0.
    """
    has_ball = np.array([1.0 if field.dog.has_ball else 0.0], dtype=np.float32)
    return np.concatenate([ray_readings(field).flatten(), has_ball])


class FetchEnv(gym.Env):
    """The Fetch game as a Gymnasium environment.

    Each episode, the dog, owner and ball spawn at random. The dog has to pick
    up the ball and bring it to its owner. The episode ends when it reaches
    the owner (with or without the ball) or leaves the field (terminated), or
    when it runs out of steps (truncated).

    Attributes:
        field: The current field. Created by reset().
        steps: Steps taken in the current episode.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = None,
        max_steps: int = MAX_STEPS_PER_EPISODE,
        pickup_action: bool = True,
    ) -> None:
        """Create the environment.

        Args:
            render_mode: "rgb_array" to let render() return pictures, or None.
            max_steps: Steps before an episode is cut off (truncated).
            pickup_action: True gives the dog a fourth action, PICK_UP_BALL,
                that it must choose to pick up the ball. False picks the ball
                up automatically on contact, with three actions, as in 2018.
        """
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.pickup_action = pickup_action

        self.action_space = gym.spaces.Discrete(4 if pickup_action else 3)
        slots_per_ray = len(DETECTABLE_KINDS) + 2
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(RAY_COUNT * slots_per_ray + 1,), dtype=np.float32
        )

        self.field = Field(ball=Ball(0.0, 0.0))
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
        super().reset(seed=seed)

        self.field = Field(ball=Ball(0.0, 0.0))
        self.field.spawn(self.np_random)
        self.steps = 0

        return observe(self.field), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one action and advance the game by one step.

        Args:
            action: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, or PICK_UP_BALL when
                pickup_action is on.

        Returns:
            The observation after the step, the step's reward, whether the
            episode ended by the game's rules (terminated), whether it was cut
            off by the step limit (truncated), and an info dict.
        """
        had_ball = self.field.dog.has_ball

        # Training libraries pass actions as NumPy integers; int() turns them
        # into the plain ints Field.movement compares against.
        self.field.movement(int(action))
        if not self.pickup_action:
            self.field.movement(PICK_UP_BALL)
        self.steps += 1

        picked_up = self.field.dog.has_ball and not had_ball
        reward = step_reward(self.field, picked_up)
        terminated = self.field.reached_owner() or self.field.is_outside()

        # A cut-off episode isn't over by the game's rules, so it's reported
        # as truncated, not terminated (see RecallEnv.step for why).
        truncated = not terminated and self.steps >= self.max_steps

        info = self._info()
        info["picked_up"] = picked_up
        return observe(self.field), reward, terminated, truncated, info

    def ray_readings(self) -> np.ndarray:
        """Return what each of the dog's rays sees now (see ray_readings)."""
        return ray_readings(self.field)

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
        dog, owner, ball = self.field.dog, self.field.owner, self.field.ball
        return {
            "steps": self.steps,
            "distance_to_owner": math.hypot(dog.x - owner.x, dog.y - owner.y),
            "distance_to_ball": 0.0 if dog.has_ball else math.hypot(dog.x - ball.x, dog.y - ball.y),
            "has_ball": dog.has_ball,
            "reached_owner": self.field.reached_owner(),
            "left_field": self.field.is_outside(),
        }
