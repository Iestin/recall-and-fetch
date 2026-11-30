import pytest

from recall_fetch.envs.field import (
    FIELD_RADIUS,
    MOVE_FORWARD,
    TURN_LEFT,
    TURN_RIGHT,
    Field,
)


def test_move_forward_facing_east():
    dog = Field(0, 0, 0)

    dog.movement(MOVE_FORWARD)

    assert dog.x == pytest.approx(0.5)
    assert dog.y == pytest.approx(0)


def test_move_forward_facing_north():
    dog = Field(0, 0, 90)

    dog.movement(MOVE_FORWARD)

    assert dog.x == pytest.approx(0)
    assert dog.y == pytest.approx(0.5)


def test_move_forward_diagonally():
    dog = Field(0, 0, 45)

    dog.movement(MOVE_FORWARD)

    assert dog.x == pytest.approx(dog.y)
    assert (dog.x**2 + dog.y**2) ** 0.5 == pytest.approx(0.5)


def test_turning_does_not_move_the_dog():
    dog = Field(3, -2, 0)

    dog.movement(TURN_LEFT)
    dog.movement(TURN_RIGHT)

    assert dog.x == 3
    assert dog.y == -2


def test_moving_does_not_turn_the_dog():
    dog = Field(0, 0, 30)

    dog.movement(MOVE_FORWARD)

    assert dog.heading == pytest.approx(30)


def test_turn_left_increases_heading():
    dog = Field(0, 0, 0)

    dog.movement(TURN_LEFT)

    assert dog.heading == pytest.approx(10)


def test_turn_right_wraps_around():
    dog = Field(0, 0, 0)

    dog.movement(TURN_RIGHT)

    assert dog.heading == pytest.approx(350)


def test_turn_left_wraps_around():
    dog = Field(0, 0, 355)

    dog.movement(TURN_LEFT)

    assert dog.heading == pytest.approx(5)


def test_unknown_action_raises_error():
    dog = Field(0, 0, 0)

    with pytest.raises(ValueError):
        dog.movement(5)


def test_center_is_inside():
    assert not Field(0, 0, 0).is_outside()


def test_on_the_edge_is_inside():
    assert not Field(FIELD_RADIUS, -FIELD_RADIUS, 0).is_outside()


@pytest.mark.parametrize("x, y", [(16, 0), (-16, 0), (0, 16), (0, -16)])
def test_past_each_edge_is_outside(x, y):
    assert Field(x, y, 0).is_outside()


def test_walking_off_the_field():
    dog = Field(14.8, 0, 0)
    assert not dog.is_outside()

    dog.movement(MOVE_FORWARD)

    assert dog.is_outside()
