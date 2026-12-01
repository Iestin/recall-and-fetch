"""Scoring each step: was the action better or worse than the critic expected?"""

import torch

from .rollout import Rollout


def compute_advantages(rollout: Rollout, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each step's advantage, and the returns the critic should learn.

    Uses Generalized Advantage Estimation (GAE). For each step:

        surprise  = reward + gamma * value(next) - value(now)
        advantage = surprise + gamma * lam * (next step's advantage)

    with value(next) and the next advantage taken as 0 where the episode
    ended. Computing it backwards, last step first, makes this one loop.

    Args:
        rollout: The recorded play.
        gamma: Discount: how much a reward one step later counts (0.99 means
            99%).
        lam: How far ahead advantages look: 0 uses only the next step, 1
            uses the whole rest of the episode.

    Returns:
        advantages: Shape (steps, games). Positive means better than expected.
        returns: advantages + values: what the critic should have predicted.
    """
    steps = rollout.rewards.shape[0]
    advantages = torch.zeros_like(rollout.rewards)
    next_advantage = torch.zeros_like(rollout.last_values)
    next_value = rollout.last_values

    for t in reversed(range(steps)):
        # 0 where the episode ended after this step: nothing that comes next
        # in the table belongs to this episode.
        continues = 1.0 - rollout.dones[t]

        surprise = rollout.rewards[t] + gamma * next_value * continues - rollout.values[t]
        advantages[t] = surprise + gamma * lam * next_advantage * continues

        next_advantage = advantages[t]
        next_value = rollout.values[t]

    return advantages, advantages + rollout.values
