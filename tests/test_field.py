import math
from collections.abc import Iterator

import numpy as np
import pytest

from recall_fetch.envs.field import (
    FIELD_MARGIN,
    FIELD_RADIUS,
    MIN_SPAWN_DISTANCE,
    MOVE_FORWARD,
    MOVE_SPEED,
    OWNER_RADIUS,
    REACH_DISTANCE,
    SECONDS_PER_STEP,
    TURN_LEFT,
    TURN_RIGHT,
    Dog,
    Field,
    Owner,
)


def test_move_forward_facing_east():
    field = Field(Dog(0, 0, 0))

    field.movement(MOVE_FORWARD)

    assert field.dog.x == pytest.approx(0.5)
    assert field.dog.y == pytest.approx(0)


def test_move_forward_facing_north():
    field = Field(Dog(0, 0, 90))

    field.movement(MOVE_FORWARD)

    assert field.dog.x == pytest.approx(0)
    assert field.dog.y == pytest.approx(0.5)


def test_move_forward_diagonally():
    field = Field(Dog(0, 0, 45))

    field.movement(MOVE_FORWARD)

    assert field.dog.x == pytest.approx(field.dog.y)
    assert (field.dog.x**2 + field.dog.y**2) ** 0.5 == pytest.approx(0.5)


def test_turning_does_not_move_the_dog():
    field = Field(Dog(3, -2, 0))

    field.movement(TURN_LEFT)
    field.movement(TURN_RIGHT)

    assert field.dog.x == 3
    assert field.dog.y == -2


def test_moving_does_not_turn_the_dog():
    field = Field(Dog(0, 0, 30))

    field.movement(MOVE_FORWARD)

    assert field.dog.heading == pytest.approx(30)


def test_turn_left_increases_heading():
    field = Field(Dog(0, 0, 0))

    field.movement(TURN_LEFT)

    assert field.dog.heading == pytest.approx(10)


def test_turn_right_wraps_around():
    field = Field(Dog(0, 0, 0))

    field.movement(TURN_RIGHT)

    assert field.dog.heading == pytest.approx(350)


def test_turn_left_wraps_around():
    field = Field(Dog(0, 0, 355))

    field.movement(TURN_LEFT)

    assert field.dog.heading == pytest.approx(5)


def test_unknown_action_raises_error():
    field = Field(Dog(0, 0, 0))

    with pytest.raises(ValueError):
        field.movement(99)


def test_center_is_inside():
    assert not Field(Dog(0, 0, 0)).is_outside()


def test_on_the_edge_is_inside():
    assert not Field(Dog(FIELD_RADIUS, -FIELD_RADIUS, 0)).is_outside()


@pytest.mark.parametrize("x, y", [(16, 0), (-16, 0), (0, 16), (0, -16)])
def test_past_each_edge_is_outside(x, y):
    assert Field(Dog(x, y, 0)).is_outside()


def test_walking_off_the_field():
    field = Field(Dog(14.8, 0, 0))
    assert not field.is_outside()

    field.movement(MOVE_FORWARD)

    assert field.is_outside()


SPAWN_TRIES = 1000


def spawn_many(seed: int = 0) -> Iterator[Field]:
    """Spawn SPAWN_TRIES times from one generator.

    Args:
        seed: Seed for the generator.

    Yields:
        The same Field after each spawn.
    """
    field = Field()
    rng = np.random.default_rng(seed)
    for _ in range(SPAWN_TRIES):
        field.spawn(rng)
        yield field


def test_spawn_stays_inside_margin():
    limit = FIELD_RADIUS - FIELD_MARGIN

    for field in spawn_many():
        for value in (field.dog.x, field.dog.y, field.owner.x, field.owner.y):
            assert -limit <= value <= limit


def test_spawn_keeps_dog_away_from_owner():
    for field in spawn_many():
        distance = math.hypot(field.dog.x - field.owner.x, field.dog.y - field.owner.y)
        assert distance >= MIN_SPAWN_DISTANCE


def test_spawn_heading_in_range():
    for field in spawn_many():
        assert 0 <= field.dog.heading < 360


def test_spawn_is_repeatable():
    first = Field()
    second = Field()

    first.spawn(np.random.default_rng(7))
    second.spawn(np.random.default_rng(7))

    assert first.dog == second.dog
    assert first.owner == second.owner


def test_spawn_changes_layout():
    field = Field()
    rng = np.random.default_rng(0)

    field.spawn(rng)
    first_dog = (field.dog.x, field.dog.y)
    first_owner = (field.owner.x, field.owner.y)

    field.spawn(rng)

    assert (field.dog.x, field.dog.y) != first_dog
    assert (field.owner.x, field.owner.y) != first_owner


def test_spawn_never_starts_reached():
    for field in spawn_many():
        assert not field.reached_owner()


def test_dog_on_owner_has_reached():
    field = Field(Dog(3, 4, 0), Owner(3, 4))

    assert field.reached_owner()


def test_dog_just_inside_reach_has_reached():
    field = Field(Dog(REACH_DISTANCE * 0.99, 0, 0), Owner(0, 0))

    assert field.reached_owner()


def test_dog_just_outside_reach_has_not_reached():
    field = Field(Dog(REACH_DISTANCE * 1.01, 0, 0), Owner(0, 0))

    assert not field.reached_owner()


def test_reach_works_in_every_direction():
    offset = REACH_DISTANCE * 0.99 / math.sqrt(2)
    field = Field(Dog(offset, -offset, 0), Owner(0, 0))

    assert field.reached_owner()


def test_reach_distance_cannot_be_stepped_over():
    # A dog walking straight through the owner lands at most half a step from
    # it, so a smaller reach distance would let it pass without reaching.
    assert REACH_DISTANCE >= MOVE_SPEED * SECONDS_PER_STEP / 2


def test_reach_distance_is_below_spawn_distance():
    assert REACH_DISTANCE < MIN_SPAWN_DISTANCE


def test_dog_reaches_owner_before_overlapping_it():
    assert REACH_DISTANCE > OWNER_RADIUS


@pytest.mark.parametrize("start_x", [-5.0, -5.1, -5.25, -5.4])
def test_walking_straight_at_owner_reaches_it(start_x):
    field = Field(Dog(start_x, 0, 0), Owner(0, 0))

    for _ in range(100):
        field.movement(MOVE_FORWARD)
        if field.reached_owner():
            break

    assert field.reached_owner()
    assert field.dog.x < 0, "the dog should arrive before walking past the owner"
