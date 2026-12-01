import warnings

import pytest
from gymnasium.utils.env_checker import check_env as gymnasium_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

from recall_fetch.envs.field import (
    CATCH_SQUIRREL,
    MOVE_FORWARD,
    SQUIRREL_SPEED,
    SECONDS_PER_STEP,
    STAY,
    TURN_LEFT,
    Dog,
    Field,
    Owner,
    Squirrel,
    Tree,
)
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.envs.squirrel import (
    CAUGHT_PENALTY,
    ESCAPE_REWARD,
    NEAR_DOG_PENALTY,
    SQUIRREL_ACTIONS,
    SQUIRREL_KINDS,
    SquirrelEnv,
    policy_controller,
    squirrel_observation,
)
from recall_fetch.envs.rays import RAY_COUNT


def squirrel_env_with(field: Field, **kwargs) -> SquirrelEnv:
    """Return a SquirrelEnv playing on the given field, with its first squirrel learning."""
    env = SquirrelEnv("recall", dog_policy=lambda observation: 0, **kwargs)
    env.reset(seed=0)
    env.dog_env.field = field
    env.me = field.squirrels[0]
    return env


def test_passes_gymnasium_and_sb3_checks():
    gymnasium_check_env(SquirrelEnv("recall", trees=True), skip_render_check=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sb3_check_env(SquirrelEnv("fetch", trees=True), warn=True)


@pytest.mark.parametrize("seed", range(20))
def test_reset_always_has_a_learning_squirrel(seed):
    env = SquirrelEnv("recall")

    env.reset(seed=seed)

    assert env.me in env.field.squirrels


def test_steering_moves_a_squirrel_at_its_speed():
    field = Field(squirrels=[Squirrel(0, 0, heading=90)])

    field.steer_squirrel(field.squirrels[0], MOVE_FORWARD)

    assert field.squirrels[0].y == pytest.approx(SQUIRREL_SPEED * SECONDS_PER_STEP)


def test_steering_turns_and_stays():
    squirrel = Squirrel(1, 1, heading=350)
    field = Field(squirrels=[squirrel])

    field.steer_squirrel(squirrel, TURN_LEFT)
    field.steer_squirrel(squirrel, STAY)

    assert squirrel.heading == pytest.approx(0)
    assert (squirrel.x, squirrel.y) == (1, 1)


def test_observation_size():
    field = Field(squirrels=[Squirrel(0, 0)])

    observation = squirrel_observation(field, field.squirrels[0])

    assert observation.shape == (RAY_COUNT * (len(SQUIRREL_KINDS) + 2),)


def test_climbing_a_tree_escapes_with_reward():
    field = Field(Dog(-10, -10, 0), Owner(10, -10), trees=[Tree(1.8, 0)],
                  squirrels=[Squirrel(0, 0, heading=0)])
    env = squirrel_env_with(field)

    _, reward, terminated, _, info = env.step(SQUIRREL_ACTIONS.index(MOVE_FORWARD))

    assert terminated and info["squirrel_escaped"]
    assert reward == pytest.approx(ESCAPE_REWARD)
    assert env.me.in_tree and env.me in env.field.squirrels


def test_touching_a_tree_is_not_yet_climbing_it():
    field = Field(Dog(-10, -10, 0), Owner(10, -10), trees=[Tree(2.3, 0)],
                  squirrels=[Squirrel(0, 0, heading=0)])
    env = squirrel_env_with(field)

    _, _, terminated, _, _ = env.step(SQUIRREL_ACTIONS.index(MOVE_FORWARD))

    assert not terminated


def test_being_caught_is_penalized():
    field = Field(Dog(0, 0, 0), Owner(10, 10), squirrels=[Squirrel(0.5, 0)])
    env = SquirrelEnv("recall", dog_policy=None)
    env.reset(seed=0)
    env.dog_env.field = field
    env.me = field.squirrels[0]
    catch = env.dog_env.actions.index(CATCH_SQUIRREL)
    env.dog_policy = lambda observation: catch

    _, reward, terminated, _, info = env.step(SQUIRREL_ACTIONS.index(STAY))

    assert terminated and info["caught"]
    assert reward == pytest.approx(CAUGHT_PENALTY + NEAR_DOG_PENALTY)


def test_being_near_the_dog_costs_a_little():
    field = Field(Dog(0, 0, 0), Owner(-10, -10), squirrels=[Squirrel(5, 5)])
    env = squirrel_env_with(field)

    _, reward, terminated, _, _ = env.step(SQUIRREL_ACTIONS.index(STAY))

    assert not terminated
    assert reward == pytest.approx(NEAR_DOG_PENALTY)


def test_policy_controller_moves_squirrels_in_the_dogs_game():
    env = RecallEnv(squirrels=True)
    env.reset(seed=0)
    env.field = Field(Dog(-10, -10, 0), Owner(10, 10), squirrels=[Squirrel(0, 0, heading=0)])
    env.squirrel_controller = policy_controller(lambda observation: SQUIRREL_ACTIONS.index(MOVE_FORWARD))

    env.step(env.actions.index(TURN_LEFT))

    assert env.field.squirrels[0].x == pytest.approx(SQUIRREL_SPEED * SECONDS_PER_STEP)
