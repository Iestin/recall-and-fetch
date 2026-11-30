import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gymnasium_check_env
from stable_baselines3.common.env_checker import check_env as sb3_check_env

import recall_fetch.envs  # noqa: F401  (registers the environment's name)
from recall_fetch.envs.field import MOVE_FORWARD, TURN_LEFT, Dog, Field, Owner
from recall_fetch.envs.recall import RecallEnv


def test_passes_gymnasium_checks():
    gymnasium_check_env(RecallEnv(), skip_render_check=True)


def test_passes_stable_baselines3_checks():
    # warn=True reports problems as warnings; turning warnings into errors
    # makes any problem fail the test.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sb3_check_env(RecallEnv(), warn=True)


def test_can_be_created_by_name():
    env = gym.make("RecallFetch/Recall-v0")

    observation, _ = env.reset(seed=0)

    assert env.observation_space.contains(observation)


def test_same_seed_gives_same_episode():
    first, second = RecallEnv(), RecallEnv()

    first_observation, _ = first.reset(seed=3)
    second_observation, _ = second.reset(seed=3)
    for _ in range(20):
        first_step = first.step(MOVE_FORWARD)
        second_step = second.step(MOVE_FORWARD)

    assert np.array_equal(first_observation, second_observation)
    assert np.array_equal(first_step[0], second_step[0])
    assert first.field.dog == second.field.dog


def test_reaching_the_owner_terminates():
    env = RecallEnv()
    env.reset(seed=0)
    env.field = Field(Dog(0, 0, 0), Owner(1.9, 0))

    _, reward, terminated, truncated, info = env.step(MOVE_FORWARD)

    assert terminated and not truncated
    assert info["reached_owner"]
    assert reward > 0


def test_leaving_the_field_terminates():
    env = RecallEnv()
    env.reset(seed=0)
    env.field = Field(Dog(14.9, 0, 0), Owner(0, 0))

    _, reward, terminated, truncated, info = env.step(MOVE_FORWARD)

    assert terminated and not truncated
    assert info["left_field"]
    assert reward < 0


def test_running_out_of_steps_truncates():
    env = RecallEnv(max_steps=5)
    env.reset(seed=0)

    # Turning on the spot can never end the episode by the game's rules.
    results = [env.step(TURN_LEFT) for _ in range(5)]

    assert not any(truncated for _, _, _, truncated, _ in results[:-1])
    _, _, terminated, truncated, _ = results[-1]
    assert truncated and not terminated


def test_reset_starts_a_fresh_episode():
    env = RecallEnv()
    env.reset(seed=0)
    for _ in range(10):
        env.step(TURN_LEFT)

    _, info = env.reset()

    assert info["steps"] == 0


def test_render_returns_a_picture():
    env = RecallEnv(render_mode="rgb_array")
    env.reset(seed=0)

    picture = env.render()

    assert picture.ndim == 3 and picture.shape[2] == 3
    assert picture.dtype == np.uint8


def test_render_without_mode_returns_nothing():
    env = RecallEnv()
    env.reset(seed=0)

    assert env.render() is None


@pytest.mark.parametrize("seed", range(5))
def test_random_episodes_always_end(seed):
    env = RecallEnv(max_steps=500)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    for _ in range(500):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break

    assert terminated or truncated
