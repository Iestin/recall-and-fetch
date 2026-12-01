"""The rules of the Fetch game: the dog has to bring the ball to its owner."""

import math

import gymnasium as gym
import numpy as np

from .field import (
    CATCH_SQUIRREL,
    STAY,
    DROP_BALL,
    MOVE_FORWARD,
    PICK_UP_BALL,
    TURN_LEFT,
    TURN_RIGHT,
    Ball,
    Field,
)
from .rays import RAY_COUNT, cast_rays
from .scenery import (
    annoyance_penalty,
    detectable_kinds,
    nearest_fleeing_squirrel_distance,
    squirrel_reward,
    targets,
)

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


def ray_readings(field: Field, kinds: list[str] = DETECTABLE_KINDS) -> np.ndarray:
    """Return what each of the dog's rays sees.

    A carried ball is with the dog, not out on the field, so the rays don't
    see it.

    Args:
        field: The current field.
        kinds: The kinds the rays can tell apart: DETECTABLE_KINDS, plus
            trees and squirrels when those are on.

    Returns:
        An array of shape (RAY_COUNT, len(kinds) + 2); see cast_rays for the
        layout of each row.
    """
    return cast_rays(
        (field.dog.x, field.dog.y), field.dog.heading, targets(field, kinds), len(kinds)
    )


def observe(field: Field, kinds: list[str] = DETECTABLE_KINDS) -> np.ndarray:
    """Return what the dog knows: its rays, plus whether it has the ball.

    The extra number is needed because once the ball is carried the rays
    can't see it, and without it a dog that sees no ball couldn't tell "I'm
    carrying it" from "it's behind me".

    Args:
        field: The current field.
        kinds: The kinds the rays can tell apart (see ray_readings).

    Returns:
        A flat array: every ray's reading joined end to end, then 1.0 if the
        dog has the ball, else 0.0.
    """
    has_ball = np.array([1.0 if field.dog.has_ball else 0.0], dtype=np.float32)
    return np.concatenate([ray_readings(field, kinds).flatten(), has_ball])


class FetchEnv(gym.Env):
    """The Fetch game as a Gymnasium environment.

    Each episode, the dog, owner and ball spawn at random. The dog has to pick
    up the ball and bring it to its owner. The episode ends when it reaches
    the owner (with or without the ball) or leaves the field (terminated), or
    when it runs out of steps (truncated). With squirrels on, catching one
    also ends the episode.

    Attributes:
        field: The current field. Created by reset().
        steps: Steps taken in the current episode.
        kinds: What the rays can tell apart, in slot order.
        actions: The field action for each action number the dog can pick.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = None,
        max_steps: int = MAX_STEPS_PER_EPISODE,
        pickup_action: bool = True,
        drop_action: bool = False,
        trees: bool = False,
        squirrels: bool = False,
        stay_action: bool = True,
    ) -> None:
        """Create the environment.

        Args:
            render_mode: "rgb_array" to let render() return pictures, or None.
            max_steps: Steps before an episode is cut off (truncated).
            pickup_action: True gives the dog an action, PICK_UP_BALL, that it
                must choose to pick up the ball. False picks the ball up
                automatically on contact, with three actions, as in 2018.
            drop_action: True gives the dog a DROP_BALL action too. Needs
                pickup_action. Off by default so earlier models still fit.
            trees: Whether to add 0 to MAX_TREES trees each episode.
            squirrels: Whether to add 0 to MAX_SQUIRRELS squirrels each episode,
                and a CATCH_SQUIRREL action.
            stay_action: Whether the dog can stand still (STAY). False gives
                the 2018 action set, which models trained before STAY need.
        """
        if drop_action and not pickup_action:
            raise ValueError("drop_action needs pickup_action")

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.pickup_action = pickup_action
        self.trees = trees
        self.squirrels = squirrels

        # Gymnasium numbers actions 0, 1, 2, ... with no gaps, so this list
        # maps each of those numbers to the field action it stands for.
        self.actions = [TURN_LEFT, TURN_RIGHT, MOVE_FORWARD]
        if pickup_action:
            self.actions.append(PICK_UP_BALL)
        if drop_action:
            self.actions.append(DROP_BALL)
        if squirrels:
            self.actions.append(CATCH_SQUIRREL)
        if stay_action:
            self.actions.append(STAY)

        self.kinds = detectable_kinds(DETECTABLE_KINDS, trees, squirrels)

        self.action_space = gym.spaces.Discrete(len(self.actions))
        slots_per_ray = len(self.kinds) + 2
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(RAY_COUNT * slots_per_ray + 1,), dtype=np.float32
        )

        self.field = self._new_field()
        self.steps = 0

        # Moves the squirrels each step. None uses the scripted rules
        # (Field.move_squirrels); a learning squirrel's training sets this to
        # move them by a trained policy instead.
        self.squirrel_controller = None
        self.picked_up_before = False

    def _new_field(self) -> Field:
        """Return an empty field with a ball and this environment's extras."""
        return Field(
            ball=Ball(0.0, 0.0), trees_enabled=self.trees, squirrels_enabled=self.squirrels
        )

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

        self.field = self._new_field()
        self.field.spawn(self.np_random)
        self.steps = 0
        self.picked_up_before = False

        return observe(self.field, self.kinds), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one action and advance the game by one step.

        Args:
            action: An index into self.actions.

        Returns:
            The observation after the step, the step's reward, whether the
            episode ended by the game's rules (terminated), whether it was cut
            off by the step limit (truncated), and an info dict.
        """
        had_ball = self.field.dog.has_ball
        squirrel_distance_before = nearest_fleeing_squirrel_distance(self.field)
        caught_before = self.field.squirrels_caught

        # Training libraries pass actions as NumPy integers; int() turns them
        # into plain ints for indexing.
        self.field.movement(self.actions[int(action)])
        if not self.pickup_action:
            self.field.movement(PICK_UP_BALL)
        if self.squirrel_controller is None:
            self.field.move_squirrels(self.np_random)
        else:
            self.squirrel_controller(self.field)
        self.steps += 1

        # Only the first pickup each episode earns PICKUP_REWARD. Otherwise a
        # dog that can drop the ball could pick it up and drop it forever,
        # collecting the reward each time.
        picked_up = self.field.dog.has_ball and not had_ball
        first_pickup = picked_up and not self.picked_up_before
        self.picked_up_before = self.picked_up_before or picked_up

        reward = step_reward(self.field, first_pickup) + squirrel_reward(
            self.field, squirrel_distance_before, caught_before, RETURN_WITH_BALL_REWARD
        )
        terminated = (
            self.field.reached_owner() or self.field.is_outside()
        )

        # A cut-off episode isn't over by the game's rules, so it's reported
        # as truncated, not terminated (see RecallEnv.step for why).
        truncated = not terminated and self.steps >= self.max_steps
        if terminated or truncated:
            reward += annoyance_penalty(self.field, RETURN_WITH_BALL_REWARD)

        info = self._info()
        info["picked_up"] = picked_up
        return observe(self.field, self.kinds), reward, terminated, truncated, info

    def ray_readings(self) -> np.ndarray:
        """Return what each of the dog's rays sees now (see ray_readings)."""
        return ray_readings(self.field, self.kinds)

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
            "squirrels_caught": self.field.squirrels_caught,
        }
