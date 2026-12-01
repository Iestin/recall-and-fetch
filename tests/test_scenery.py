import math

import numpy as np
import pytest

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.field import (
    CATCH_SQUIRREL,
    DOG_RADIUS,
    DROP_BALL,
    MAX_SQUIRRELS,
    MAX_TREES,
    MIN_SPAWN_DISTANCE,
    MOVE_FORWARD,
    PICK_UP_BALL,
    SQUIRREL_FLEE_DISTANCE,
    SQUIRREL_SPEED,
    SQUIRREL_WANDER_SPEED,
    SECONDS_PER_STEP,
    STAY,
    TREE_RADIUS,
    Ball,
    Dog,
    Field,
    Owner,
    Squirrel,
    Tree,
)
from recall_fetch.envs.recall import REACH_REWARD, RecallEnv
from recall_fetch.envs.scenery import ANNOYANCE_SHARE, CATCH_REWARD_SHARE, CHASE_REWARD_SHARE


# Trees


def test_tree_blocks_the_dog():
    field = Field(Dog(0, 0, 0), trees=[Tree(TREE_RADIUS + DOG_RADIUS + 0.3, 0)])

    field.movement(MOVE_FORWARD)

    assert (field.dog.x, field.dog.y) == (0, 0)


def test_dog_walks_past_a_tree_beside_it():
    field = Field(Dog(0, 0, 0), trees=[Tree(1, 5)])

    field.movement(MOVE_FORWARD)

    assert field.dog.x == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(100))
def test_spawn_with_everything_never_overlaps(seed):
    field = Field(ball=Ball(0, 0), trees_enabled=True, squirrels_enabled=True)
    field.spawn(np.random.default_rng(seed))

    things = [(field.dog.x, field.dog.y, 0), (field.owner.x, field.owner.y, 0),
              (field.ball.x, field.ball.y, 0)]
    things += [(t.x, t.y, TREE_RADIUS) for t in field.trees]
    things += [(s.x, s.y, 0) for s in field.squirrels]

    assert len(field.trees) <= MAX_TREES and len(field.squirrels) <= MAX_SQUIRRELS
    for i, (x1, y1, r1) in enumerate(things):
        for x2, y2, r2 in things[:i]:
            assert math.hypot(x1 - x2, y1 - y2) >= r1 + r2 + MIN_SPAWN_DISTANCE - 1e-9


def test_extras_keep_the_plain_layout():
    plain = Field()
    extras = Field(trees_enabled=True, squirrels_enabled=True)

    plain.spawn(np.random.default_rng(3))
    extras.spawn(np.random.default_rng(3))

    assert plain.dog == extras.dog and plain.owner == extras.owner


# Squirrels


RNG = np.random.default_rng(0)


def test_squirrel_wanders_slowly_while_the_dog_is_far():
    field = Field(Dog(-10, -10, 0), squirrels=[Squirrel(5, 5)])

    field.move_squirrels(RNG)

    moved = math.hypot(field.squirrels[0].x - 5, field.squirrels[0].y - 5)
    assert moved == pytest.approx(SQUIRREL_WANDER_SPEED * SECONDS_PER_STEP) or moved == 0


@pytest.mark.parametrize("seed", range(20))
def test_wandering_never_leaves_the_field_or_climbs_a_tree(seed):
    rng = np.random.default_rng(seed)
    field = Field(Dog(-12, -12, 0), trees=[Tree(5, 5)], squirrels=[Squirrel(8, 8)])

    for _ in range(300):
        field.move_squirrels(rng)

    assert len(field.squirrels) == 1 and not field.squirrels[0].in_tree


def test_squirrel_flees_away_from_the_dog():
    field = Field(Dog(0, 0, 0), squirrels=[Squirrel(3, 0)])

    field.move_squirrels(RNG)

    assert field.squirrels[0].x == pytest.approx(3 + SQUIRREL_SPEED * SECONDS_PER_STEP)


def test_squirrel_climbs_into_a_tree_and_stays():
    field = Field(Dog(0, 0, 0), trees=[Tree(5, 4)], squirrels=[Squirrel(4, 0)])

    for _ in range(30):
        field.move_squirrels(RNG)

    squirrel = field.squirrels[0]
    assert squirrel.in_tree
    assert math.hypot(squirrel.x - 5, squirrel.y - 4) < TREE_RADIUS


def test_squirrel_up_a_tree_cant_be_caught():
    field = Field(Dog(0, 0, 0), trees=[Tree(0.5, 0)], squirrels=[Squirrel(0.5, 0, in_tree=True)])

    field.movement(CATCH_SQUIRREL)

    assert field.squirrels_caught == 0


def test_running_off_the_field_removes_the_squirrel():
    field = Field(Dog(10, 0, 0), squirrels=[Squirrel(14.9, 0)])

    field.move_squirrels(RNG)

    assert field.squirrels == []


def test_squirrel_ignores_a_tree_past_the_dog():
    field = Field(Dog(0, 0, 0), trees=[Tree(-5, 0)], squirrels=[Squirrel(3, 0)])

    field.move_squirrels(RNG)

    assert field.squirrels[0].x > 3


def test_catching_removes_the_squirrel_and_counts_it():
    field = Field(Dog(0, 0, 0), squirrels=[Squirrel(0.5, 0), Squirrel(-6, 6)])

    field.movement(CATCH_SQUIRREL)

    assert field.squirrels_caught == 1
    assert field.squirrels == [Squirrel(-6, 6)]


def test_catching_out_of_reach_does_nothing():
    field = Field(Dog(0, 0, 0), squirrels=[Squirrel(3, 0)])

    field.movement(CATCH_SQUIRREL)

    assert field.squirrels_caught == 0


def test_stay_changes_nothing():
    field = Field(Dog(1, 2, 30))

    field.movement(STAY)

    assert field.dog == Dog(1, 2, 30)


# The environments


def test_actions_and_observation_grow_with_the_extras():
    plain = RecallEnv(stay_action=False)
    extras = RecallEnv(trees=True, squirrels=True)

    assert plain.action_space.n == 3 and extras.action_space.n == 5
    assert plain.observation_space.shape == (60,)
    assert extras.observation_space.shape == (100,)
    assert FetchEnv(drop_action=True, squirrels=True).action_space.n == 7


def test_drop_needs_the_pickup_action():
    with pytest.raises(ValueError):
        FetchEnv(pickup_action=False, drop_action=True)


def test_catching_pays_now_and_the_episode_goes_on():
    env = RecallEnv(squirrels=True)
    env.reset(seed=0)
    env.field = Field(Dog(0, 0, 0), Owner(10, 10), squirrels=[Squirrel(0.5, 0)])

    _, reward, terminated, _, info = env.step(env.actions.index(CATCH_SQUIRREL))

    assert not terminated and info["squirrels_caught"] == 1
    assert reward == pytest.approx(-1 / 5000 + CATCH_REWARD_SHARE * REACH_REWARD)


def test_owner_annoyance_is_charged_when_the_episode_ends():
    env = RecallEnv(squirrels=True)
    env.reset(seed=0)
    env.field = Field(Dog(0, 0, 0), Owner(1.9, 0), squirrels=[Squirrel(0.5, 0)])
    env.step(env.actions.index(CATCH_SQUIRREL))

    _, reward, terminated, _, _ = env.step(env.actions.index(MOVE_FORWARD))

    assert terminated
    assert reward == pytest.approx(-1 / 5000 + REACH_REWARD - ANNOYANCE_SHARE * REACH_REWARD)


def test_a_catch_is_a_net_loss():
    assert CATCH_REWARD_SHARE - ANNOYANCE_SHARE < 0


def test_closing_in_on_a_fleeing_squirrel_pays_the_chase_reward():
    env = RecallEnv(squirrels=True)
    env.reset(seed=0)
    env.field = Field(Dog(0, 0, 0), Owner(-10, -10), squirrels=[Squirrel(3, 0)])

    _, reward, _, _, _ = env.step(env.actions.index(MOVE_FORWARD))

    assert reward == pytest.approx(-1 / 5000 + CHASE_REWARD_SHARE * REACH_REWARD)


def test_only_the_first_pickup_is_rewarded():
    env = FetchEnv(drop_action=True)
    env.reset(seed=0)
    env.field = Field(Dog(0, 0, 0), Owner(10, 10), Ball(0.5, 0))
    pick, drop = env.actions.index(PICK_UP_BALL), env.actions.index(DROP_BALL)

    _, first, _, _, _ = env.step(pick)
    env.step(drop)
    _, second, _, _, info = env.step(pick)

    assert info["has_ball"]
    assert first > 1 and second < 0
