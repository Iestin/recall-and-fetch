import math
from dataclasses import dataclass

import numpy as np

TURN_SPEED = 100.0  # degrees per second
MOVE_SPEED = 5.0  # units per second
SECONDS_PER_STEP = 0.1

# The field runs from -FIELD_RADIUS to FIELD_RADIUS on both axes.
FIELD_RADIUS = 15.0

# Spawning keeps everything this far inside the edge, so no episode starts one
# step from failing.
FIELD_MARGIN = 2.0

# Spawning keeps the dog at least this far from the owner, so no episode starts
# already won.
MIN_SPAWN_DISTANCE = 2.0

# The actions the dog can take.
TURN_LEFT = 0
TURN_RIGHT = 1
MOVE_FORWARD = 2

# The owner's size, as a circle the dog's rays can hit. The rays spread apart
# with distance, so a smaller owner often falls between two of them: at 0.5,
# an owner in front of the dog went unseen in about half of all spawns, at 1.0
# in under a fifth.
OWNER_RADIUS = 1.0

# How close the dog must get to the owner to reach it, measured between their
# centers: the owner's radius plus half a unit for the dog's own body.
REACH_DISTANCE = OWNER_RADIUS + 0.5


@dataclass
class Owner:
    """The person the dog has to reach.

    Attributes:
        x: Position along the x axis.
        y: Position along the y axis.
    """

    x: float
    y: float


@dataclass
class Dog:
    """The agent: a position plus the direction it is facing.

    Attributes:
        x: Position along the x axis.
        y: Position along the y axis.
        heading: Facing direction in degrees, in [0, 360). 0 faces +x and
            90 faces +y.
    """

    x: float
    y: float
    heading: float


class Field:
    """The state of the playing field and the rules for moving around it.

    Attributes:
        dog: The dog, which moves with movement().
        owner: The owner, which stays where it is placed.
    """

    def __init__(self, dog: Dog | None = None, owner: Owner | None = None) -> None:
        """Create a field holding the given dog and owner.

        Args:
            dog: The dog. Defaults to the center, facing 0 degrees.
            owner: The owner. Defaults to the center.
        """
        # Defaults are created here, not written as Dog(...) in the signature,
        # because a default in the signature is made once and shared by every
        # Field.
        if owner is None:
            owner = Owner(0.0, 0.0)

        if dog is None:
            dog = Dog(0.0, 0.0, 0.0)

        self.owner = owner
        self.dog = dog

    def movement(self, action: int) -> None:
        """Apply one action to the dog, advancing the game by one step.

        Turning changes only the heading, and moving changes only the position.

        Args:
            action: TURN_LEFT, TURN_RIGHT or MOVE_FORWARD.

        Raises:
            ValueError: If action is not one of the three actions.
        """
        if action == TURN_LEFT:
            self.dog.heading = self.dog.heading + TURN_SPEED * SECONDS_PER_STEP
        elif action == TURN_RIGHT:
            self.dog.heading = self.dog.heading - TURN_SPEED * SECONDS_PER_STEP
        elif action == MOVE_FORWARD:
            angle = math.radians(self.dog.heading)
            self.dog.x = self.dog.x + MOVE_SPEED * SECONDS_PER_STEP * math.cos(angle)
            self.dog.y = self.dog.y + MOVE_SPEED * SECONDS_PER_STEP * math.sin(angle)
        else:
            raise ValueError(f"unknown action: {action}")

        self.dog.heading = self.dog.heading % 360

    def is_outside(self) -> bool:
        """Return whether the dog has left the field.

        A dog exactly on the edge still counts as inside.
        """
        return abs(self.dog.x) > FIELD_RADIUS or abs(self.dog.y) > FIELD_RADIUS

    def spawn(self, rng: np.random.Generator) -> None:
        """Place the owner and dog at random starting positions.

        Both are placed at least FIELD_MARGIN inside the edge, with the dog at
        least MIN_SPAWN_DISTANCE from the owner, and the dog gets a random
        heading.

        Args:
            rng: The random number generator to draw from. Passing it in, rather
                than creating one here, lets a seeded generator replay the same
                layouts.
        """
        spawn_radius = FIELD_RADIUS - FIELD_MARGIN

        def random_point():
            return (rng.uniform(-spawn_radius, spawn_radius),
                    rng.uniform(-spawn_radius, spawn_radius))

        self.owner.x, self.owner.y = random_point()
        self.dog.x, self.dog.y = random_point()

        while math.hypot(self.dog.x - self.owner.x, self.dog.y - self.owner.y) < MIN_SPAWN_DISTANCE:
            self.dog.x, self.dog.y = random_point()

        self.dog.heading = rng.uniform(0, 360)

    def reached_owner(self) -> bool:
        """Return whether the dog has reached the owner."""
        return math.hypot(self.dog.x - self.owner.x, self.dog.y - self.owner.y) < REACH_DISTANCE
