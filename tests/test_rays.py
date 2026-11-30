import math

import numpy as np
import pytest

from recall_fetch.envs.rays import (
    RAY_COUNT,
    RAY_LENGTH,
    RAY_SPREAD_DEGREES,
    Target,
    cast_rays,
    ray_angles,
    ray_circle_distance,
)

RADIUS = 0.5
MAX_LENGTH = 30.0


def test_ray_pointing_straight_at_circle_hits_its_near_edge():
    distance = ray_circle_distance((0, 0), 0, (5, 0), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(4.5)


def test_ray_pointing_away_misses():
    assert ray_circle_distance((0, 0), 180, (5, 0), RADIUS, MAX_LENGTH) is None


def test_ray_passing_beside_circle_misses():
    assert ray_circle_distance((0, 0), 0, (5, 3), RADIUS, MAX_LENGTH) is None


def test_ray_off_center_hits_further_in():
    # The center is 0.3 off the ray, so the ray enters sqrt(0.5² - 0.3²) = 0.4
    # before the point level with the center.
    distance = ray_circle_distance((0, 0), 0, (5, 0.3), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(4.6)


def test_ray_grazing_the_edge_touches_it():
    distance = ray_circle_distance((0, 0), 0, (5, RADIUS), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(5.0)


def test_diagonal_ray_hits():
    distance = ray_circle_distance((0, 0), 45, (3, 3), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(math.hypot(3, 3) - RADIUS)


def test_ray_from_any_origin_hits():
    distance = ray_circle_distance((-2, 7), 90, (-2, 10), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(2.5)


def test_circle_beyond_max_length_is_missed():
    assert ray_circle_distance((0, 0), 0, (40, 0), RADIUS, MAX_LENGTH) is None


def test_circle_just_within_max_length_is_hit():
    distance = ray_circle_distance((0, 0), 0, (MAX_LENGTH + 0.4, 0), RADIUS, MAX_LENGTH)

    assert distance == pytest.approx(MAX_LENGTH - 0.1)


def test_origin_inside_circle_is_distance_zero():
    assert ray_circle_distance((5.2, 0), 0, (5, 0), RADIUS, MAX_LENGTH) == 0.0


def test_rays_fan_out_evenly_around_the_heading():
    angles = ray_angles(30)

    assert len(angles) == RAY_COUNT
    assert angles[0] == pytest.approx(30 - RAY_SPREAD_DEGREES / 2)
    assert angles[-1] == pytest.approx(30 + RAY_SPREAD_DEGREES / 2)
    assert np.diff(angles) == pytest.approx(RAY_SPREAD_DEGREES / (RAY_COUNT - 1))


def point_along(angle_degrees, distance):
    """Return the point `distance` from the origin in direction `angle_degrees`."""
    angle = math.radians(angle_degrees)
    return (distance * math.cos(angle), distance * math.sin(angle))


def test_seeing_nothing():
    readings = cast_rays((0, 0), 0, [], kind_count=1)

    assert readings.shape == (RAY_COUNT, 3)
    assert (readings == [0, 1, 1]).all()


def test_ray_pointing_at_a_target_reports_its_kind_and_distance():
    ray = 7
    angle = ray_angles(0)[ray]
    target = Target(kind=0, center=point_along(angle, 10), radius=RADIUS)

    readings = cast_rays((0, 0), 0, [target], kind_count=1)

    assert readings[ray] == pytest.approx([1, 0, (10 - RADIUS) / RAY_LENGTH])
    assert readings[ray + 2, 1] == 1, "a ray further round should see nothing"


def test_nearer_target_hides_one_behind_it():
    ray = 12
    angle = ray_angles(0)[ray]
    near = Target(kind=1, center=point_along(angle, 5), radius=RADIUS)
    far = Target(kind=0, center=point_along(angle, 15), radius=RADIUS)

    readings = cast_rays((0, 0), 0, [far, near], kind_count=2)

    assert readings[ray] == pytest.approx([0, 1, 0, (5 - RADIUS) / RAY_LENGTH])


def test_target_behind_the_dog_is_not_seen():
    behind = Target(kind=0, center=(-5, 0), radius=RADIUS)

    readings = cast_rays((0, 0), 0, [behind], kind_count=1)

    assert (readings[:, 1] == 1).all()


def test_each_ray_reports_exactly_one_thing():
    targets = [Target(0, (5, 1), RADIUS), Target(1, (8, -3), 2.0)]

    readings = cast_rays((0, 0), 0, targets, kind_count=2)

    assert (readings[:, :3].sum(axis=1) == 1).all()
