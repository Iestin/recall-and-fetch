import pytest

from recall_fetch.envs.field import Dog, Field, Owner
from recall_fetch.envs.rays import RAY_COUNT
from recall_fetch.envs.recall import (
    DETECTABLE_KINDS,
    LEAVE_PENALTY,
    MAX_STEPS_PER_EPISODE,
    OWNER_KIND,
    REACH_REWARD,
    STEP_PENALTY,
    observe,
    step_reward,
)


def test_ordinary_step_gets_only_the_step_penalty():
    field = Field(Dog(0, 0, 0), Owner(10, 10))

    assert step_reward(field) == pytest.approx(STEP_PENALTY)


def test_reaching_the_owner_adds_the_reach_reward():
    field = Field(Dog(0, 0, 0), Owner(0, 0))

    assert step_reward(field) == pytest.approx(STEP_PENALTY + REACH_REWARD)


def test_leaving_the_field_adds_the_leave_penalty():
    field = Field(Dog(16, 0, 0), Owner(0, 0))

    assert step_reward(field) == pytest.approx(STEP_PENALTY + LEAVE_PENALTY)


def test_step_penalties_never_outweigh_reaching_the_owner():
    worst_case_penalties = STEP_PENALTY * MAX_STEPS_PER_EPISODE

    assert worst_case_penalties + REACH_REWARD >= 0


def test_observation_has_one_reading_per_ray():
    observation = observe(Field(Dog(0, 0, 0), Owner(5, 5)))

    assert observation.shape == (RAY_COUNT * (len(DETECTABLE_KINDS) + 2),)


def test_owner_straight_ahead_and_close_is_seen():
    observation = observe(Field(Dog(0, 0, 0), Owner(3, 0))).reshape(RAY_COUNT, -1)

    assert observation[:, OWNER_KIND].sum() >= 1


def test_owner_behind_is_not_seen():
    observation = observe(Field(Dog(0, 0, 0), Owner(-5, 0))).reshape(RAY_COUNT, -1)

    assert observation[:, OWNER_KIND].sum() == 0
