import math

import pytest
import torch

from recall_fetch.ppo.loss import clipped_policy_loss, ppo_loss
from recall_fetch.ppo.networks import ActorCritic

CLIP = 0.2


def loss_for(ratio: float, advantage: float) -> float:
    """The clipped policy loss for one action with this ratio and advantage."""
    old = torch.tensor([0.0])
    new = torch.tensor([math.log(ratio)])
    return clipped_policy_loss(new, old, torch.tensor([advantage]), CLIP).item()


def test_unchanged_policy_scores_the_plain_advantage():
    assert loss_for(1.0, 2.0) == pytest.approx(-2.0)


def test_gain_past_the_cap_is_not_counted():
    # Ratio 1.5 on a good action would score 1.5 * 2, but counts only 1.2 * 2.
    assert loss_for(1.5, 2.0) == pytest.approx(-1.2 * 2.0)


def test_shrinking_a_bad_action_past_the_cap_is_not_counted():
    # Ratio 0.5 on a bad action would score 0.5 * -2, but counts only 0.8 * -2.
    assert loss_for(0.5, -2.0) == pytest.approx(-(0.8 * -2.0))


def test_moving_the_wrong_way_is_counted_in_full():
    # Ratio 0.5 on a good action is a step backwards: no clipping softens it.
    assert loss_for(0.5, 2.0) == pytest.approx(-(0.5 * 2.0))


def test_training_makes_good_actions_more_likely_and_bad_ones_less():
    torch.manual_seed(0)
    model = ActorCritic(4, 3)
    observations = torch.rand(1, 4).repeat(2, 1)  # the same situation twice
    actions = torch.tensor([2, 0])  # action 2 turned out well, action 0 badly
    advantages = torch.tensor([1.0, -1.0])
    with torch.no_grad():
        before = model.distribution(observations[:1]).probs[0]
        old_log_probs = model.distribution(observations).log_prob(actions)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(5):
        loss, _ = ppo_loss(model, observations, actions, old_log_probs, advantages,
                           returns=torch.zeros(2))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    after = model.distribution(observations[:1]).probs[0]
    assert after[2] > before[2]
    assert after[0] < before[0]


def test_stats_report_each_part():
    model = ActorCritic(4, 3)
    observations = torch.rand(8, 4)
    actions = torch.randint(0, 3, (8,))
    with torch.no_grad():
        old_log_probs = model.distribution(observations).log_prob(actions)

    _, stats = ppo_loss(model, observations, actions, old_log_probs, torch.randn(8), torch.randn(8))

    assert set(stats) == {"policy_loss", "value_loss", "entropy", "clip_fraction"}
    assert stats["clip_fraction"] == 0.0  # nothing has changed yet, so nothing is clipped
    assert stats["entropy"] == pytest.approx(math.log(3), abs=0.01)
