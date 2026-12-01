"""The squirrel's side of the game: a learning squirrel trying to escape the dog.

Training two learning agents at once isn't something Stable-Baselines3 does,
so they take turns: one learns while the other is frozen. To the learner, the
frozen one is just part of the game. SquirrelEnv is the game as one squirrel
sees it, with the dog played by a frozen policy. policy_controller does the
reverse, letting frozen squirrels move inside the dog's game.
"""

import math
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from .fetch import FetchEnv
from .field import (
    DOG_RADIUS,
    MOVE_FORWARD,
    SQUIRREL_FLEE_DISTANCE,
    SQUIRREL_RADIUS,
    STAY,
    TREE_RADIUS,
    TURN_LEFT,
    TURN_RIGHT,
    Field,
    Squirrel,
)
from .rays import RAY_COUNT, Target, cast_rays
from .recall import RecallEnv

# What a squirrel's rays can tell apart, in slot order.
SQUIRREL_KINDS = ["dog", "tree", "squirrel"]

# A squirrel's actions: the dog's movement actions, plus standing still.
SQUIRREL_ACTIONS = [TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, STAY]

ESCAPE_REWARD = 1.0
CAUGHT_PENALTY = -1.0

# Every step spent within SQUIRREL_FLEE_DISTANCE of the dog costs a little, so
# the squirrel learns to keep its distance, not just to escape at the end.
NEAR_DOG_PENALTY = -0.01

GAMES = {"recall": RecallEnv, "fetch": FetchEnv}

Policy = Callable[[np.ndarray], int]


def squirrel_observation(field: Field, squirrel: Squirrel) -> np.ndarray:
    """Return what one squirrel sees: its rays, flattened.

    Args:
        field: The current field.
        squirrel: The squirrel looking.

    Returns:
        RAY_COUNT * (len(SQUIRREL_KINDS) + 2) numbers, laid out as in cast_rays.
    """
    targets = [Target(SQUIRREL_KINDS.index("dog"), (field.dog.x, field.dog.y), DOG_RADIUS)]
    targets += [
        Target(SQUIRREL_KINDS.index("tree"), (t.x, t.y), TREE_RADIUS) for t in field.trees
    ]
    targets += [
        Target(SQUIRREL_KINDS.index("squirrel"), (s.x, s.y), SQUIRREL_RADIUS)
        for s in field.squirrels
        if s is not squirrel
    ]
    readings = cast_rays((squirrel.x, squirrel.y), squirrel.heading, targets, len(SQUIRREL_KINDS))
    return readings.flatten()


def policy_controller(policy: Policy) -> Callable[[Field], None]:
    """Return a squirrel controller that moves every squirrel by a policy.

    Set it as a dog environment's squirrel_controller to train the dog
    against learned squirrels.

    Args:
        policy: Picks an action index into SQUIRREL_ACTIONS from a squirrel's
            observation.

    Returns:
        A function that moves all squirrels one step, then removes escapees.
    """

    def control(field: Field) -> None:
        for squirrel in field.squirrels:
            action = SQUIRREL_ACTIONS[policy(squirrel_observation(field, squirrel))]
            field.steer_squirrel(squirrel, action)
        field.update_squirrels()

    return control


class SquirrelEnv(gym.Env):
    """The game as one learning squirrel sees it, as a Gymnasium environment.

    Underneath runs a dog environment with squirrels on; the dog is played by
    a frozen policy. One squirrel is the learner. Any others follow
    other_squirrels_policy, or the scripted rules when that is None. The
    squirrel's episode ends when it escapes, by climbing a tree or leaving
    the field, or is caught (terminated), or when the dog's episode ends
    first (truncated).

    Attributes:
        dog_env: The dog's game being played underneath.
        me: The learning squirrel.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        game: str = "recall",
        dog_policy: Policy | None = None,
        other_squirrels_policy: Policy | None = None,
        render_mode: str | None = None,
        **dog_env_kwargs,
    ) -> None:
        """Create the environment.

        Args:
            game: "recall" or "fetch": the dog's game underneath.
            dog_policy: Picks the dog's action from the dog's observation. None
                picks random actions.
            other_squirrels_policy: Moves the other squirrels from their
                observations. None uses the scripted rules.
            render_mode: "rgb_array" to let render() return pictures, or None.
            **dog_env_kwargs: Passed to the dog's environment (e.g. trees=True).
                Squirrels are always on.
        """
        self.render_mode = render_mode
        self.dog_env = GAMES[game](squirrels=True, **dog_env_kwargs)
        self.dog_policy = dog_policy
        self.other_squirrels_policy = other_squirrels_policy
        self.dog_env.squirrel_controller = self._move_squirrels

        self.action_space = gym.spaces.Discrete(len(SQUIRREL_ACTIONS))
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(RAY_COUNT * (len(SQUIRREL_KINDS) + 2),), dtype=np.float32
        )

        self.me: Squirrel | None = None
        self._my_action = STAY
        self._escaped = False
        self._dog_observation = None

    @property
    def field(self) -> Field:
        """The field being played on."""
        return self.dog_env.field

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Start a new episode, with at least one squirrel to be the learner.

        Args:
            seed: Seeds the layouts, as for the dog's environment.
            options: Unused; part of the Gymnasium interface.

        Returns:
            The learning squirrel's first observation, and an info dict.
        """
        super().reset(seed=seed)
        if seed is not None:
            self.dog_env.action_space.seed(seed)

        # Spawning can place no squirrels at all; keep drawing layouts until
        # there is one to learn with.
        self._dog_observation, _ = self.dog_env.reset(seed=seed)
        while not self.field.squirrels:
            self._dog_observation, _ = self.dog_env.reset()

        self.me = self.field.squirrels[0]
        self._escaped = False
        return squirrel_observation(self.field, self.me), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Let the dog and every squirrel take one step.

        Args:
            action: The learning squirrel's action, an index into SQUIRREL_ACTIONS.

        Returns:
            The squirrel's observation after the step, its reward, whether it
            escaped or was caught (terminated), whether the dog's episode ended
            first (truncated), and an info dict.
        """
        self._my_action = SQUIRREL_ACTIONS[int(action)]

        if self.dog_policy is None:
            dog_action = self.dog_env.action_space.sample()
        else:
            dog_action = self.dog_policy(self._dog_observation)

        # The dog moves first (and may catch), then the dog's environment calls
        # _move_squirrels, which moves the learner by self._my_action.
        self._dog_observation, _, dog_done, dog_cut_off, _ = self.dog_env.step(dog_action)

        caught = not self._escaped and self.me not in self.field.squirrels
        distance = math.hypot(self.me.x - self.field.dog.x, self.me.y - self.field.dog.y)

        reward = 0.0
        if self._escaped:
            reward += ESCAPE_REWARD
        elif caught:
            reward += CAUGHT_PENALTY
        if distance < SQUIRREL_FLEE_DISTANCE:
            reward += NEAR_DOG_PENALTY

        terminated = self._escaped or caught
        truncated = not terminated and (dog_done or dog_cut_off)
        info = self._info()
        info["caught"] = caught
        return squirrel_observation(self.field, self.me), reward, terminated, truncated, info

    def _move_squirrels(self, field: Field) -> None:
        """Move every squirrel one step: the learner by its action, the rest by policy or script."""
        for squirrel in field.squirrels:
            if squirrel is self.me:
                field.steer_squirrel(squirrel, self._my_action)
            elif self.other_squirrels_policy is None:
                field.scripted_step(squirrel, self.np_random)
            else:
                action = self.other_squirrels_policy(squirrel_observation(field, squirrel))
                field.steer_squirrel(squirrel, SQUIRREL_ACTIONS[action])

        field.update_squirrels()
        if self.me.in_tree or self.me not in field.squirrels and field.squirrel_left_field(self.me):
            self._escaped = True

    def ray_readings(self) -> np.ndarray:
        """Return what the learning squirrel's rays see now, shaped (RAY_COUNT, slots)."""
        return squirrel_observation(self.field, self.me).reshape(RAY_COUNT, -1)

    def render(self) -> np.ndarray | None:
        """Return a picture of the current field if render_mode is "rgb_array"."""
        if self.render_mode != "rgb_array":
            return None
        from .render import field_to_array

        return field_to_array(self.field)

    def _info(self) -> dict:
        """Return extra details, including the dog's, so recording works as for the dog."""
        info = self.dog_env._info()
        info["squirrel_escaped"] = self._escaped
        return info
