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
DROP_BALL = 4
CATCH_SQUIRREL = 5
STAY = 6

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

# The dog's body size, for bumping into things.
DOG_RADIUS = 0.5

# Trees are circles that block the dog's movement and its rays.
TREE_RADIUS = 1.5

# When enabled, each episode gets a random number of trees and squirrels, from
# none up to these.
MAX_TREES = 5
MAX_SQUIRRELS = 3

# Squirrels are small, like the ball, and slower than the dog (5 units/s), so a
# dog that commits to a chase can catch one before it reaches a tree.
SQUIRREL_RADIUS = 0.5
SQUIRREL_SPEED = 4.0  # units per second

# A scripted squirrel wanders slowly until the dog comes this close, then flees.
SQUIRREL_FLEE_DISTANCE = 8.0
SQUIRREL_WANDER_SPEED = 2.0  # units per second
SQUIRREL_WANDER_TURN = 30.0  # most it turns per step while wandering, in degrees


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


@dataclass
class Tree:
    """A tree: blocks the dog's movement and its line of sight.

    Attributes:
        x: Position along the x axis.
        y: Position along the y axis.
    """

    x: float
    y: float


@dataclass
class Squirrel:
    """A squirrel: a distraction the dog can chase and catch.

    A squirrel whose center is inside a tree has climbed it: it stays there,
    drawn on the tree, and can't be caught. Caught squirrels and squirrels
    that leave the field are removed.

    Attributes:
        x: Position along the x axis.
        y: Position along the y axis.
        heading: Facing direction in degrees, as for the dog.
        in_tree: Whether it is up a tree.
    """

    x: float
    y: float
    heading: float = 0.0
    in_tree: bool = False


class Field:
    """The state of the playing field and the rules for moving around it.

    Attributes:
        dog: The dog, which moves with movement().
        owner: The owner, which stays where it is placed.
        ball: The ball, which the dog can pick up with PICK_UP_BALL, or None
            when the game has no ball (Recall).
        trees: The trees on the field (empty for none).
        squirrels: The squirrels still on the field (empty for none).
        squirrels_caught: How many squirrels the dog has caught.
    """

    def __init__(self, dog: Dog | None = None, owner: Owner | None = None, ball: Ball | None = None, trees_enabled: bool = False, squirrels_enabled: bool = False, trees: list[Tree] | None = None, squirrels: list[Squirrel] | None = None) -> None:
        """Create a field holding the given dog, owner, ball, trees and squirrels.

        Args:
            dog: The dog. Defaults to the center, facing 0 degrees.
            owner: The owner. Defaults to the center.
            ball: The ball, or None for no ball (Recall).
            trees_enabled: Whether spawn() places trees, 0 to MAX_TREES of them.
            squirrels_enabled: Whether spawn() places squirrels, 0 to
                MAX_SQUIRRELS of them.
            trees: Trees to start with, or None for none. Useful in tests;
                spawn() replaces them when trees_enabled is on.
            squirrels: Squirrels to start with, or None for none. Useful in
                tests; spawn() replaces them when squirrels_enabled is on.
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
        self.trees_enabled = trees_enabled
        self.squirrels_enabled = squirrels_enabled

        self.trees = trees if trees is not None else []
        self.squirrels = squirrels if squirrels is not None else []
        self.squirrels_caught = 0

    def movement(self, action: int) -> None:
        """Apply one action to the dog, advancing the game by one step.

        Turning changes only the heading, and moving changes only the position.
        A move into a tree doesn't happen. A carried ball moves with the dog.
        Picking up, dropping and catching do nothing unless they're possible
        (near the ball, carrying it, near a squirrel).

        Args:
            action: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICK_UP_BALL,
                DROP_BALL, CATCH_SQUIRREL or STAY.

        Raises:
            ValueError: If action is not one of the seven actions.
        """
        if action == TURN_LEFT:
            self.dog.heading = self.dog.heading + TURN_SPEED * SECONDS_PER_STEP
        elif action == TURN_RIGHT:
            self.dog.heading = self.dog.heading - TURN_SPEED * SECONDS_PER_STEP
        elif action == MOVE_FORWARD:
            angle = math.radians(self.dog.heading)
            next_x = self.dog.x + MOVE_SPEED * SECONDS_PER_STEP * math.cos(angle)
            next_y = self.dog.y + MOVE_SPEED * SECONDS_PER_STEP * math.sin(angle)

            if self.is_blocked_by_trees(next_x, next_y):
                return

            self.dog.x = next_x
            self.dog.y = next_y

            if self.dog.has_ball:
                self.ball.x = self.dog.x
                self.ball.y = self.dog.y
        elif action == PICK_UP_BALL:
            if self.is_near_ball():
                self.dog.has_ball = True
                self.ball.x = self.dog.x
                self.ball.y = self.dog.y
        elif action == DROP_BALL:
            if self.dog.has_ball:
                self.dog.has_ball = False
                self.ball.x = self.dog.x
                self.ball.y = self.dog.y
        elif action == CATCH_SQUIRREL:
            squirrel = self.squirrel_in_reach()
            if squirrel is not None:
                self.squirrels.remove(squirrel)
                self.squirrels_caught += 1
        elif action == STAY:
            pass
        else:
            raise ValueError(f"unknown action: {action}")

        self.dog.heading = self.dog.heading % 360

    def is_blocked_by_trees(self, dog_x: float, dog_y: float) -> bool:
        """Return whether a dog at (dog_x, dog_y) would overlap a tree."""
        return any(
            math.hypot(dog_x - tree.x, dog_y - tree.y) < TREE_RADIUS + DOG_RADIUS
            for tree in self.trees
        )

    def is_near_ball(self) -> bool:
        """Return whether the dog can pick up the ball right now.

        False if there is no ball or the dog already has it. Otherwise, whether
        the dog is within PICKUP_DISTANCE of the ball.
        """
        if self.ball is None or self.dog.has_ball:
            return False

        return math.hypot(self.dog.x - self.ball.x, self.dog.y - self.ball.y) < PICKUP_DISTANCE

    def squirrel_in_reach(self) -> "Squirrel | None":
        """Return a squirrel within PICKUP_DISTANCE of the dog, or None.

        The same reach as for the ball. Squirrels up a tree are out of reach.
        If several are in reach, the nearest.
        """
        in_reach = [
            squirrel for squirrel in self.squirrels
            if not squirrel.in_tree
            and math.hypot(self.dog.x - squirrel.x, self.dog.y - squirrel.y) < PICKUP_DISTANCE
        ]
        if not in_reach:
            return None
        return min(in_reach, key=lambda s: math.hypot(self.dog.x - s.x, self.dog.y - s.y))

    def move_squirrels(self, rng: np.random.Generator) -> None:
        """Advance every squirrel one step by the scripted rules."""
        for squirrel in self.squirrels:
            self.scripted_step(squirrel, rng)
        self.update_squirrels()

    def scripted_step(self, squirrel: Squirrel, rng: np.random.Generator) -> None:
        """Move one squirrel one step by the scripted rules.

        Up a tree, it stays. Once the dog is within SQUIRREL_FLEE_DISTANCE, it
        flees at SQUIRREL_SPEED: into the nearest tree that isn't past the
        dog, or else straight away from the dog. Otherwise it wanders.

        Args:
            squirrel: The squirrel to move.
            rng: Random generator for wandering.
        """
        if squirrel.in_tree:
            return

        from_dog_x = squirrel.x - self.dog.x
        from_dog_y = squirrel.y - self.dog.y
        if math.hypot(from_dog_x, from_dog_y) >= SQUIRREL_FLEE_DISTANCE:
            self._wander_step(squirrel, rng)
            return

        target = self._escape_tree(squirrel, from_dog_x, from_dog_y)
        if target is not None:
            dx, dy = target.x - squirrel.x, target.y - squirrel.y
        else:
            dx, dy = from_dog_x, from_dog_y
        length = math.hypot(dx, dy)
        if length > 0:
            step = min(SQUIRREL_SPEED * SECONDS_PER_STEP, length)
            squirrel.heading = math.degrees(math.atan2(dy, dx)) % 360
            squirrel.x += step * dx / length
            squirrel.y += step * dy / length

    def _wander_step(self, squirrel: Squirrel, rng: np.random.Generator) -> None:
        """Drift one step in a slowly changing direction, avoiding trees and the edge.

        Wandering shouldn't climb trees or leave the field by accident, so a
        step that would do either turns the squirrel around instead.
        """
        squirrel.heading = (squirrel.heading + rng.uniform(-SQUIRREL_WANDER_TURN, SQUIRREL_WANDER_TURN)) % 360
        angle = math.radians(squirrel.heading)
        step = SQUIRREL_WANDER_SPEED * SECONDS_PER_STEP
        next_x = squirrel.x + step * math.cos(angle)
        next_y = squirrel.y + step * math.sin(angle)

        edge = FIELD_RADIUS - FIELD_MARGIN
        into_tree = any(
            math.hypot(next_x - tree.x, next_y - tree.y) < TREE_RADIUS + SQUIRREL_RADIUS
            for tree in self.trees
        )
        if into_tree or abs(next_x) > edge or abs(next_y) > edge:
            squirrel.heading = (squirrel.heading + 180) % 360
            return
        squirrel.x, squirrel.y = next_x, next_y

    def steer_squirrel(self, squirrel: Squirrel, action: int) -> None:
        """Move one squirrel by an action, as a learning squirrel does.

        Squirrels turn as fast as the dog but run at SQUIRREL_SPEED. Trees
        don't block them: they climb in, and can climb back out.

        Args:
            squirrel: The squirrel to move.
            action: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD or STAY.
        """
        if action == TURN_LEFT:
            squirrel.heading = (squirrel.heading + TURN_SPEED * SECONDS_PER_STEP) % 360
        elif action == TURN_RIGHT:
            squirrel.heading = (squirrel.heading - TURN_SPEED * SECONDS_PER_STEP) % 360
        elif action == MOVE_FORWARD:
            angle = math.radians(squirrel.heading)
            squirrel.x += SQUIRREL_SPEED * SECONDS_PER_STEP * math.cos(angle)
            squirrel.y += SQUIRREL_SPEED * SECONDS_PER_STEP * math.sin(angle)
        elif action != STAY:
            raise ValueError(f"unknown squirrel action: {action}")

    def squirrel_left_field(self, squirrel: Squirrel) -> bool:
        """Return whether a squirrel has run off the field."""
        return abs(squirrel.x) > FIELD_RADIUS or abs(squirrel.y) > FIELD_RADIUS

    def update_squirrels(self) -> None:
        """After squirrels move: mark who is up a tree, and remove those off the field.

        A squirrel is up a tree when its center is inside the tree's circle,
        so it's drawn overlapping the tree, not just touching it.
        """
        for squirrel in self.squirrels:
            squirrel.in_tree = any(
                math.hypot(squirrel.x - tree.x, squirrel.y - tree.y) < TREE_RADIUS
                for tree in self.trees
            )
        self.squirrels = [s for s in self.squirrels if not self.squirrel_left_field(s)]

    def _escape_tree(self, squirrel: Squirrel, from_dog_x: float, from_dog_y: float) -> "Tree | None":
        """Return the nearest tree a squirrel can flee to, or None.

        A tree only counts if it lies on the squirrel's side, away from the dog:
        the direction to it is within 90 degrees of straight away from the dog.
        A positive dot product between the two directions means exactly that.
        """
        options = [
            tree for tree in self.trees
            if (tree.x - squirrel.x) * from_dog_x + (tree.y - squirrel.y) * from_dog_y > 0
        ]
        if not options:
            return None
        return min(options, key=lambda t: math.hypot(t.x - squirrel.x, t.y - squirrel.y))

    def is_outside(self) -> bool:
        """Return whether the dog has left the field.

        A dog exactly on the edge still counts as inside.
        """
        return abs(self.dog.x) > FIELD_RADIUS or abs(self.dog.y) > FIELD_RADIUS

    def spawn(self, rng: np.random.Generator) -> None:
        """Place everything on the field at random, with nothing overlapping.

        Everything is placed at least FIELD_MARGIN inside the edge. The gap
        between any two things is at least MIN_SPAWN_DISTANCE, measured from
        their edges for trees (which are big) and from their centers for
        everything else. The dog gets a random heading and starts without the
        ball. Trees and squirrels, when enabled, get a random count each time.

        Args:
            rng: The random number generator to draw from. Passing it in, rather
                than creating one here, lets a seeded generator replay the same
                layouts.
        """
        spawn_radius = FIELD_RADIUS - FIELD_MARGIN

        # Everything placed so far, as (x, y, size): size is how far the
        # object reaches from its center when checking for room.
        placed: list[tuple[float, float, float]] = []

        def place(size: float = 0.0) -> tuple[float, float]:
            """Pick a random spot with room for an object of this size, and claim it."""
            while True:
                x = rng.uniform(-spawn_radius, spawn_radius)
                y = rng.uniform(-spawn_radius, spawn_radius)
                if all(
                    math.hypot(x - other_x, y - other_y) >= size + other_size + MIN_SPAWN_DISTANCE
                    for other_x, other_y, other_size in placed
                ):
                    placed.append((x, y, size))
                    return x, y

        # The order matters: the owner, dog, ball and heading draw their random
        # numbers first, exactly as before trees and squirrels existed, so the
        # same seed still gives the same layout for them. Anything added later
        # goes after them.
        self.owner.x, self.owner.y = place()
        self.dog.x, self.dog.y = place()
        if self.ball is not None:
            self.ball.x, self.ball.y = place()
        self.dog.heading = rng.uniform(0, 360)
        self.dog.has_ball = False
        self.squirrels_caught = 0

        if self.trees_enabled:
            tree_count = rng.integers(0, MAX_TREES + 1)
            self.trees = [Tree(*place(TREE_RADIUS)) for _ in range(tree_count)]
        if self.squirrels_enabled:
            squirrel_count = rng.integers(0, MAX_SQUIRRELS + 1)
            self.squirrels = [
                Squirrel(*place(), heading=rng.uniform(0, 360)) for _ in range(squirrel_count)
            ]

    def reached_owner(self) -> bool:
        """Return whether the dog has reached the owner."""
        return math.hypot(self.dog.x - self.owner.x, self.dog.y - self.owner.y) < REACH_DISTANCE
