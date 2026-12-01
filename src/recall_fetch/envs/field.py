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
PICK_UP_BALL = 3

# The owner's size, as a circle the dog's rays can hit. The rays spread apart
# with distance, so a smaller owner often falls between two of them: at 0.5,
# an owner in front of the dog went unseen in about half of all spawns, at 1.0
# in under a fifth.
OWNER_RADIUS = 1.0

# How close the dog must get to the owner to reach it, measured between their
# centers: the owner's radius plus half a unit for the dog's own body.
REACH_DISTANCE = OWNER_RADIUS + 0.5

# The ball's size, as a circle the dog can pick up.
BALL_RADIUS = 0.5

# How close the dog must get to the ball to pick it up, measured between their
# centers: the ball's radius plus half a unit for the dog's own body.
PICKUP_DISTANCE = BALL_RADIUS + 0.5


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
        has_ball: Whether the dog is carrying the ball.
    """

    x: float
    y: float
    heading: float
    has_ball: bool = False


@dataclass
class Ball:
    """The ball the dog can pick up and carry.

    Attributes:
        x: Position along the x axis. Follows the dog while it's carried.
        y: Position along the y axis. Follows the dog while it's carried.
    """

    x: float
    y: float


class Field:
    """The state of the playing field and the rules for moving around it.

    Attributes:
        dog: The dog, which moves with movement().
        owner: The owner, which stays where it is placed.
        ball: The ball, which the dog can pick up with PICK_UP_BALL, or None
            when the game has no ball (Recall).
    """

    def __init__(self, dog: Dog | None = None, owner: Owner | None = None, ball: Ball | None = None) -> None:
        """Create a field holding the given dog, owner and ball.

        Args:
            dog: The dog. Defaults to the center, facing 0 degrees.
            owner: The owner. Defaults to the center.
            ball: The ball, or None for no ball (Recall).
        """
        # Defaults are created here, not written as Dog(...) in the signature,
        # because a default in the signature is made once and shared by every
        # Field.
        if owner is None:
            owner = Owner(0.0, 0.0)

        if dog is None:
            dog = Dog(0.0, 0.0, 0.0, False)

        self.owner = owner
        self.dog = dog
        self.ball = ball

    def movement(self, action: int) -> None:
        """Apply one action to the dog, advancing the game by one step.

        Turning changes only the heading, and moving changes only the position.
        A carried ball moves with the dog. Picking up does nothing unless the
        dog is near the ball (see is_near_ball).

        Args:
            action: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD or PICK_UP_BALL.

        Raises:
            ValueError: If action is not one of the four actions.
        """
        if action == TURN_LEFT:
            self.dog.heading = self.dog.heading + TURN_SPEED * SECONDS_PER_STEP
        elif action == TURN_RIGHT:
            self.dog.heading = self.dog.heading - TURN_SPEED * SECONDS_PER_STEP
        elif action == MOVE_FORWARD:
            angle = math.radians(self.dog.heading)
            self.dog.x = self.dog.x + MOVE_SPEED * SECONDS_PER_STEP * math.cos(angle)
            self.dog.y = self.dog.y + MOVE_SPEED * SECONDS_PER_STEP * math.sin(angle)
            if self.dog.has_ball:
                self.ball.x = self.dog.x
                self.ball.y = self.dog.y
        elif action == PICK_UP_BALL:
            if self.is_near_ball():
                self.dog.has_ball = True
                self.ball.x = self.dog.x
                self.ball.y = self.dog.y
        else:
            raise ValueError(f"unknown action: {action}")

        self.dog.heading = self.dog.heading % 360

    def is_near_ball(self) -> bool:
        """Return whether the dog can pick up the ball right now.

        False if there is no ball or the dog already has it. Otherwise, whether
        the dog is within PICKUP_DISTANCE of the ball.
        """
        if self.ball is None or self.dog.has_ball:
            return False

        return math.hypot(self.dog.x - self.ball.x, self.dog.y - self.ball.y) < PICKUP_DISTANCE

    def is_outside(self) -> bool:
        """Return whether the dog has left the field.

        A dog exactly on the edge still counts as inside.
        """
        return abs(self.dog.x) > FIELD_RADIUS or abs(self.dog.y) > FIELD_RADIUS

    def spawn(self, rng: np.random.Generator) -> None:
        """Place the owner, dog and ball (if any) at random starting positions.

        All are placed at least FIELD_MARGIN inside the edge and at least
        MIN_SPAWN_DISTANCE from each other. The dog gets a random heading and
        starts without the ball.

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

        # The ball is placed after the dog, so Recall (no ball) draws exactly
        # the same random numbers as before the ball existed: its seeds keep
        # giving the same layouts.
        if self.ball is not None:
            self.ball.x, self.ball.y = random_point()
            while (math.hypot(self.dog.x - self.ball.x, self.dog.y - self.ball.y) < MIN_SPAWN_DISTANCE
                   or math.hypot(self.owner.x - self.ball.x, self.owner.y - self.ball.y) < MIN_SPAWN_DISTANCE):
                self.ball.x, self.ball.y = random_point()

        self.dog.heading = rng.uniform(0, 360)
        self.dog.has_ball = False

    def reached_owner(self) -> bool:
        """Return whether the dog has reached the owner."""
        return math.hypot(self.dog.x - self.owner.x, self.dog.y - self.owner.y) < REACH_DISTANCE
