"""Trees and squirrels: the optional extras shared by Recall and Fetch."""

import math

from .field import (
    BALL_RADIUS,
    OWNER_RADIUS,
    SQUIRREL_FLEE_DISTANCE,
    SQUIRREL_RADIUS,
    TREE_RADIUS,
    Field,
)
from .rays import Target

# Squirrel rewards are shares of the game's reward for reaching the owner
# (Recall's owner is worth 1, Fetch's 20), so they scale with the game.
#
# Chasing and catching are fun right away, but the owner is annoyed by each
# catch, charged when the episode ends however it ends, so walking off can't
# dodge it. A catch therefore nets 0.25 - 0.5 = -0.25: tempting now, a mistake
# overall. That's the self-control the dog has to learn.
CATCH_REWARD_SHARE = 0.25
CHASE_REWARD_SHARE = 0.0025  # per step spent closing in
ANNOYANCE_SHARE = 0.5  # per catch, at the end of the episode


def detectable_kinds(base_kinds: list[str], trees: bool, squirrels: bool) -> list[str]:
    """Return the kinds the rays can tell apart, given which extras are on.

    The extras go after the game's own kinds, so with them off the list, and
    the observation, are exactly as before and earlier models still work.

    Args:
        base_kinds: The game's own kinds, e.g. ["owner"] for Recall.
        trees: Whether trees are on.
        squirrels: Whether squirrels are on.

    Returns:
        The full list of kinds, in slot order.
    """
    kinds = list(base_kinds)
    if trees:
        kinds.append("tree")
    if squirrels:
        kinds.append("squirrel")
    return kinds


def targets(field: Field, kinds: list[str]) -> list[Target]:
    """Return everything on the field the rays can hit, for the given kinds.

    Args:
        field: The current field.
        kinds: The game's detectable kinds; a kind's index is its slot.

    Returns:
        One Target per visible object. A carried ball isn't on the field, so
        it isn't a target.
    """
    found = [Target(kinds.index("owner"), (field.owner.x, field.owner.y), OWNER_RADIUS)]
    if "ball" in kinds and not field.dog.has_ball:
        found.append(Target(kinds.index("ball"), (field.ball.x, field.ball.y), BALL_RADIUS))
    if "tree" in kinds:
        found += [Target(kinds.index("tree"), (t.x, t.y), TREE_RADIUS) for t in field.trees]
    if "squirrel" in kinds:
        found += [
            Target(kinds.index("squirrel"), (s.x, s.y), SQUIRREL_RADIUS) for s in field.squirrels
        ]
    return found


def nearest_fleeing_squirrel_distance(field: Field) -> float | None:
    """Return the distance to the nearest squirrel close enough to flee, or None.

    Squirrels up a tree don't count: they're out of reach, so there's no chase.
    """
    distances = [
        math.hypot(field.dog.x - s.x, field.dog.y - s.y) for s in field.squirrels if not s.in_tree
    ]
    close = [d for d in distances if d < SQUIRREL_FLEE_DISTANCE]
    return min(close) if close else None


def squirrel_reward(
    field: Field, distance_before: float | None, caught_before: int, owner_reward: float
) -> float:
    """Return the squirrel part of a step's reward, apart from annoyance.

    Args:
        field: The field after the step (dog and squirrels both moved).
        distance_before: nearest_fleeing_squirrel_distance before the step.
        caught_before: field.squirrels_caught before the step.
        owner_reward: The game's reward for reaching the owner, which the
            squirrel rewards are shares of.

    Returns:
        CATCH_REWARD_SHARE of owner_reward for each catch this step;
        otherwise CHASE_REWARD_SHARE of it if the dog closed in on a fleeing
        squirrel; otherwise 0.
    """
    catches = field.squirrels_caught - caught_before
    if catches:
        return catches * CATCH_REWARD_SHARE * owner_reward

    distance_after = nearest_fleeing_squirrel_distance(field)
    if distance_before is not None and distance_after is not None and distance_after < distance_before:
        return CHASE_REWARD_SHARE * owner_reward
    return 0.0


def annoyance_penalty(field: Field, owner_reward: float) -> float:
    """Return the owner's annoyance, charged once when an episode ends.

    Args:
        field: The field at the end of the episode.
        owner_reward: The game's reward for reaching the owner.

    Returns:
        A penalty (zero or negative): ANNOYANCE_SHARE of owner_reward per catch.
    """
    return -ANNOYANCE_SHARE * owner_reward * field.squirrels_caught
