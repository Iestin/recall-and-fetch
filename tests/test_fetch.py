import math
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gymnasium_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

import recall_fetch.envs  # noqa: F401  (registers the environments' names)
from recall_fetch.envs.fetch import (
    BALL_KIND,
    DETECTABLE_KINDS,
    LEAVE_PENALTY,
    PICKUP_REWARD,
    RETURN_WITH_BALL_REWARD,
    RETURN_WITHOUT_BALL_PENALTY,
    STEP_PENALTY,
    FetchEnv,
    observe,
    step_reward,
)
from recall_fetch.envs.field import (
    MIN_SPAWN_DISTANCE,
    MOVE_FORWARD,
    PICK_UP_BALL,
    TURN_LEFT,
    Ball,
    Dog,
    Field,
    Owner,
)
from recall_fetch.envs.rays import RAY_COUNT


def fetch_env_with(field: Field, **kwargs) -> FetchEnv:
    """Return a FetchEnv whose field is replaced by the given one."""
    env = FetchEnv(**kwargs)
    env.reset(seed=0)
    env.field = field
    return env


# Field: the ball itself


def test_field_without_ball_has_none():
    assert Field().ball is None


@pytest.mark.parametrize("seed", range(200))
def test_ball_spawns_away_from_dog_and_owner(seed):
    field = Field(ball=Ball(0, 0))
    field.spawn(np.random.default_rng(seed))

    assert math.hypot(field.ball.x - field.dog.x, field.ball.y - field.dog.y) >= MIN_SPAWN_DISTANCE
    assert math.hypot(field.ball.x - field.owner.x, field.ball.y - field.owner.y) >= MIN_SPAWN_DISTANCE
    assert not field.dog.has_ball


def test_spawn_drops_a_carried_ball():
    field = Field(Dog(0, 0, 0, has_ball=True), ball=Ball(0, 0))

    field.spawn(np.random.default_rng(0))

    assert not field.dog.has_ball


def test_adding_a_ball_keeps_recall_layouts():
    without_ball = Field()
    with_ball = Field(ball=Ball(0, 0))

    without_ball.spawn(np.random.default_rng(5))
    with_ball.spawn(np.random.default_rng(5))

    assert (without_ball.dog.x, without_ball.dog.y) == (with_ball.dog.x, with_ball.dog.y)
    assert without_ball.owner == with_ball.owner


def test_pick_up_near_ball():
    field = Field(Dog(0, 0, 0), ball=Ball(0.5, 0))

    field.movement(PICK_UP_BALL)

    assert field.dog.has_ball


def test_pick_up_far_from_ball_does_nothing():
    field = Field(Dog(0, 0, 0), ball=Ball(5, 0))

    field.movement(PICK_UP_BALL)

    assert not field.dog.has_ball
    assert field.ball == Ball(5, 0)


def test_pick_up_without_ball_does_nothing():
    field = Field(Dog(0, 0, 0))

    field.movement(PICK_UP_BALL)

    assert not field.dog.has_ball


def test_carried_ball_moves_with_dog():
    field = Field(Dog(0, 0, 0), ball=Ball(0.5, 0))
    field.movement(PICK_UP_BALL)

    for _ in range(4):
        field.movement(MOVE_FORWARD)

    assert (field.ball.x, field.ball.y) == (field.dog.x, field.dog.y)


# Rewards


@pytest.mark.parametrize(
    "dog, picked_up, expected",
    [
        (Dog(0, 0, 0), False, STEP_PENALTY),
        (Dog(0, 0, 0), True, STEP_PENALTY + PICKUP_REWARD),
        (Dog(9.5, 0, 0, has_ball=True), False, STEP_PENALTY + RETURN_WITH_BALL_REWARD),
        (Dog(9.5, 0, 0), False, STEP_PENALTY + RETURN_WITHOUT_BALL_PENALTY),
        (Dog(16, 0, 0), False, STEP_PENALTY + LEAVE_PENALTY),
    ],
    ids=["ordinary", "pickup", "owner with ball", "owner without ball", "left field"],
)
def test_step_reward(dog, picked_up, expected):
    field = Field(dog, Owner(10, 0), Ball(-5, -5))

    assert step_reward(field, picked_up) == pytest.approx(expected)


# Observation


def test_observation_is_rays_plus_has_ball_flag():
    observation = observe(Field(Dog(0, 0, 0), Owner(5, 5), Ball(-5, 5)))

    assert observation.shape == (RAY_COUNT * (len(DETECTABLE_KINDS) + 2) + 1,)
    assert observation[-1] == 0.0


def test_ball_ahead_is_seen_until_carried():
    field = Field(Dog(0, 0, 0), Owner(-8, 0), Ball(0.5, 0))
    rays_before = observe(field)[:-1].reshape(RAY_COUNT, -1)

    field.movement(PICK_UP_BALL)
    observation = observe(field)
    rays_after = observation[:-1].reshape(RAY_COUNT, -1)

    assert rays_before[:, BALL_KIND].sum() >= 1
    assert rays_after[:, BALL_KIND].sum() == 0
    assert observation[-1] == 1.0


# The environment


@pytest.mark.parametrize("pickup_action", [True, False])
def test_passes_gymnasium_and_sb3_checks(pickup_action):
    gymnasium_check_env(FetchEnv(pickup_action=pickup_action), skip_render_check=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sb3_check_env(FetchEnv(pickup_action=pickup_action), warn=True)


def test_can_be_created_by_name():
    env = gym.make("RecallFetch/Fetch-v0")

    observation, _ = env.reset(seed=0)

    assert env.observation_space.contains(observation)


def test_action_count_depends_on_pickup_and_stay():
    assert FetchEnv(pickup_action=True).action_space.n == 5
    assert FetchEnv(pickup_action=False).action_space.n == 4
    assert FetchEnv(pickup_action=False, stay_action=False).action_space.n == 3


def test_pickup_action_rewards_once():
    env = fetch_env_with(Field(Dog(0, 0, 0), Owner(10, 10), Ball(0.5, 0)))

    _, first_reward, _, _, first_info = env.step(PICK_UP_BALL)
    _, second_reward, _, _, _ = env.step(PICK_UP_BALL)

    assert first_info["picked_up"] and first_info["has_ball"]
    assert first_reward == pytest.approx(STEP_PENALTY + PICKUP_REWARD)
    assert second_reward == pytest.approx(STEP_PENALTY)


def test_touching_ball_without_pickup_action_does_not_pick_up():
    env = fetch_env_with(Field(Dog(0, 0, 0), Owner(10, 10), Ball(0.5, 0)))

    _, _, _, _, info = env.step(TURN_LEFT)

    assert not info["has_ball"]


def test_auto_pickup_on_contact():
    env = fetch_env_with(
        Field(Dog(0, 0, 0), Owner(10, 10), Ball(0.5, 0)), pickup_action=False
    )

    _, reward, _, _, info = env.step(TURN_LEFT)

    assert info["has_ball"]
    assert reward == pytest.approx(STEP_PENALTY + PICKUP_REWARD)


def test_bringing_the_ball_terminates_with_big_reward():
    env = fetch_env_with(Field(Dog(0, 0, 0, has_ball=True), Owner(1.9, 0), Ball(0, 0)))

    _, reward, terminated, truncated, _ = env.step(MOVE_FORWARD)

    assert terminated and not truncated
    assert reward == pytest.approx(STEP_PENALTY + RETURN_WITH_BALL_REWARD)


def test_reaching_owner_without_ball_terminates_with_penalty():
    env = fetch_env_with(Field(Dog(0, 0, 0), Owner(1.9, 0), Ball(-5, -5)))

    _, reward, terminated, _, _ = env.step(MOVE_FORWARD)

    assert terminated
    assert reward == pytest.approx(STEP_PENALTY + RETURN_WITHOUT_BALL_PENALTY)


def test_same_seed_gives_same_layout():
    first, second = FetchEnv(), FetchEnv()

    first.reset(seed=3)
    second.reset(seed=3)

    assert first.field.ball == second.field.ball
    assert first.field.dog == second.field.dog


@pytest.mark.parametrize("seed", range(5))
def test_random_episodes_always_end(seed):
    env = FetchEnv(max_steps=500)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    for _ in range(500):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break

    assert terminated or truncated
