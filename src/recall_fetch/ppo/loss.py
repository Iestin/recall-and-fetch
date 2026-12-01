"""The PPO loss: the number training makes smaller."""

import torch

from .networks import ActorCritic


def clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """Return the actor's part of the loss, with PPO's clipping.

    ratio = new probability of each action / its probability when taken.
    Training wants ratio * advantage to be large: positive-advantage actions
    more likely, negative ones less likely. Clipping only counts the ratio
    between 1 - clip and 1 + clip, so one update can't change the dog's
    behavior too far: the "Proximal" in PPO.

    Args:
        new_log_probs: Log-probabilities of the actions under the current actor.
        old_log_probs: Log-probabilities of the same actions when they were taken.
        advantages: How much better than expected each action turned out.
        clip: How far the ratio may move from 1 (0.2 means 0.8 to 1.2).

    Returns:
        One number. Negated, because training makes losses smaller and we
        want ratio * advantage larger.
    """
    # Probabilities are stored as logs. Subtracting logs then exp() divides
    # the probabilities: exp(log a - log b) = a / b.
    ratio = torch.exp(new_log_probs - old_log_probs)

    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * advantages

    # Taking the smaller of the two means clipping only ever removes the gain
    # from going too far. It never helps: a step in the wrong direction is
    # still counted in full.
    return -torch.min(unclipped, clipped).mean()


def ppo_loss(
    model: ActorCritic,
    observations: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip: float = 0.2,
    value_weight: float = 0.5,
    entropy_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return PPO's total loss for a batch of steps, and numbers for logging.

    total = actor loss + value_weight * critic loss - entropy_weight * entropy

    Args:
        model: The actor and critic being trained.
        observations: What the dog saw, shape (batch, observation size).
        actions: What it did, shape (batch,).
        old_log_probs: Log-probabilities of those actions when taken.
        advantages: From compute_advantages.
        returns: From compute_advantages: what the critic should predict.
        clip: How far the probability ratio may move from 1.
        value_weight: How much the critic's error counts.
        entropy_weight: How much keeping actions random is rewarded. 0 by
            default, matching Stable-Baselines3.

    Returns:
        The total loss (for training), and a dict of its parts for logging:
        policy_loss, value_loss, entropy, and clip_fraction (the share of
        steps where clipping kicked in).
    """
    # Scaling advantages to an average of 0 and a spread of 1 keeps the size
    # of each update steady whatever the reward scale (Recall's 1 or Fetch's
    # 20). SB3 does this too. The small number avoids dividing by zero.
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    distribution = model.distribution(observations)
    new_log_probs = distribution.log_prob(actions)

    policy_loss = clipped_policy_loss(new_log_probs, old_log_probs, advantages, clip)
    value_loss = ((model.value(observations) - returns) ** 2).mean()
    entropy = distribution.entropy().mean()

    total = policy_loss + value_weight * value_loss - entropy_weight * entropy

    with torch.no_grad():
        ratio = torch.exp(new_log_probs - old_log_probs)
        clip_fraction = ((ratio - 1).abs() > clip).float().mean()

    stats = {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "clip_fraction": clip_fraction.item(),
    }
    return total, stats
