"""Ray casting: how the dog sees the objects around it."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

RAY_COUNT = 20
RAY_SPREAD_DEGREES = 180.0  # the fan of rays covers this angle, centered on the heading
RAY_LENGTH = 30.0


@dataclass
class Target:
    """Something the rays can see: a circle of a given kind.

    Attributes:
        kind: Which kind of object this is, as an index into the game's list
            of detectable kinds (e.g. 0 for the owner in Recall).
        center: The circle's center, as (x, y).
        radius: The circle's radius.
    """

    kind: int
    center: tuple[float, float]
    radius: float


def ray_angles(heading: float) -> np.ndarray:
    """Return the direction of each ray, spread evenly around a heading.

    Args:
        heading: The direction the dog faces, in degrees.

    Returns:
        RAY_COUNT angles in degrees, from heading - RAY_SPREAD_DEGREES / 2
        (the dog's right) to heading + RAY_SPREAD_DEGREES / 2 (its left).
    """
    half_spread = RAY_SPREAD_DEGREES / 2
    return heading + np.linspace(-half_spread, half_spread, RAY_COUNT)


def cast_rays(
    origin: tuple[float, float],
    heading: float,
    targets: Sequence[Target],
    kind_count: int,
) -> np.ndarray:
    """Cast every ray and report what each one sees.

    Each ray reports the nearest target it hits, so a closer object hides
    anything behind it on that ray.

    Args:
        origin: Where the rays start (the dog's position), as (x, y).
        heading: The direction the dog faces, in degrees.
        targets: Everything the rays can hit.
        kind_count: How many kinds of object the game can detect. Each kind
            gets its own slot in every ray's reading.

    Returns:
        An array of shape (RAY_COUNT, kind_count + 2). For each ray, in
        order: one slot per kind (1 for the kind it hit, else 0), then a
        "hit nothing" slot, then the distance to the hit divided by
        RAY_LENGTH (1.0 when nothing was hit).
    """
    nothing_slot = kind_count
    distance_slot = kind_count + 1
    readings = np.zeros((RAY_COUNT, kind_count + 2), dtype=np.float32)

    for ray, angle in enumerate(ray_angles(heading)):
        nearest_distance = None
        nearest_kind = None
        for target in targets:
            distance = ray_circle_distance(
                origin, angle, target.center, target.radius, RAY_LENGTH
            )
            if distance is not None and (nearest_distance is None or distance < nearest_distance):
                nearest_distance = distance
                nearest_kind = target.kind

        if nearest_distance is None:
            readings[ray, nothing_slot] = 1.0
            readings[ray, distance_slot] = 1.0
        else:
            readings[ray, nearest_kind] = 1.0
            readings[ray, distance_slot] = nearest_distance / RAY_LENGTH

    return readings


def ray_circle_distance(
    origin: tuple[float, float],
    angle_degrees: float,
    center: tuple[float, float],
    radius: float,
    max_length: float,
) -> float | None:
    """Return how far a ray travels before it first touches a circle.

    Args:
        origin: Where the ray starts, as (x, y).
        angle_degrees: The ray's direction in degrees, using the same
            convention as headings: 0 points along +x and 90 along +y.
        center: The circle's center, as (x, y).
        radius: The circle's radius.
        max_length: How far the ray reaches. Circles further away are missed.

    Returns:
        The distance from origin to the first point where the ray touches the
        circle, or None if it doesn't touch it within max_length. If the
        origin is inside the circle, the distance is 0.
    """
    origin_x, origin_y = origin
    center_x, center_y = center

    # A direction of length 1, so that distances along the ray come out in
    # game units.
    angle = math.radians(angle_degrees)
    direction_x, direction_y = math.cos(angle), math.sin(angle)

    to_center_x = center_x - origin_x
    to_center_y = center_y - origin_y
    to_center_squared = to_center_x**2 + to_center_y**2

    if to_center_squared <= radius**2:
        return 0.0

    # The dot product of to_center with the unit direction is how far along
    # the ray the center lines up. Negative means the circle is behind.
    along = to_center_x * direction_x + to_center_y * direction_y
    if along < 0:
        return None

    # Pythagoras: to_center is the hypotenuse of a right triangle whose other
    # sides are `along` and the gap between the center and the ray's line.
    # Squared values are kept to avoid a square root until it's needed.
    gap_squared = to_center_squared - along**2
    if gap_squared > radius**2:
        return None

    # Pythagoras again, inside the circle: from where the center lines up,
    # step back to where the ray first crosses the circle's edge.
    entry = along - math.sqrt(radius**2 - gap_squared)
    if entry > max_length:
        return None

    return entry
