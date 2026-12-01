import torch

from recall_fetch.ppo.advantages import compute_advantages
from recall_fetch.ppo.rollout import Rollout


def one_game(rewards, values, dones, last_value):
    """Build a rollout for a single game from plain lists (only what GAE reads)."""
    column = lambda numbers: torch.tensor(numbers, dtype=torch.float32).unsqueeze(1)
    steps = len(rewards)
    return Rollout(
        observations=torch.zeros(steps, 1, 1),
        actions=torch.zeros(steps, 1, dtype=torch.long),
        log_probs=torch.zeros(steps, 1),
        values=column(values),
        rewards=column(rewards),
        dones=column(dones),
        last_values=torch.tensor([last_value], dtype=torch.float32),
    )


def flat(tensor):
    return tensor.squeeze(1).tolist()


def test_no_discount_full_lookahead_sums_the_rewards_ahead():
    rollout = one_game([1, 1, 1], values=[0, 0, 0], dones=[0, 0, 0], last_value=0)

    advantages, _ = compute_advantages(rollout, gamma=1.0, lam=1.0)

    assert flat(advantages) == [3, 2, 1]


def test_episode_end_stops_looking_ahead():
    rollout = one_game([1, 1, 1], values=[0, 0, 0], dones=[0, 1, 0], last_value=0)

    advantages, _ = compute_advantages(rollout, gamma=1.0, lam=1.0)

    assert flat(advantages) == [2, 1, 1]


def test_discount_shrinks_later_rewards():
    rollout = one_game([0, 0, 1], values=[0, 0, 0], dones=[0, 0, 0], last_value=0)

    advantages, _ = compute_advantages(rollout, gamma=0.5, lam=1.0)

    assert flat(advantages) == [0.25, 0.5, 1]


def test_lambda_zero_is_just_one_step_of_surprise():
    rollout = one_game([1, 0], values=[0.5, 2.0], dones=[0, 0], last_value=4.0)

    advantages, _ = compute_advantages(rollout, gamma=0.5, lam=0.0)

    # step 0: 1 + 0.5 * 2.0 - 0.5 = 1.5     step 1: 0 + 0.5 * 4.0 - 2.0 = 0
    assert flat(advantages) == [1.5, 0.0]


def test_unfinished_end_uses_the_last_value():
    rollout = one_game([0], values=[0], dones=[0], last_value=10.0)

    advantages, _ = compute_advantages(rollout, gamma=0.9, lam=0.95)

    assert flat(advantages) == [9.0]


def test_returns_are_advantages_plus_values():
    rollout = one_game([1, 2], values=[0.3, 0.7], dones=[0, 1], last_value=5.0)

    advantages, returns = compute_advantages(rollout, gamma=0.99, lam=0.95)

    assert torch.allclose(returns, advantages + rollout.values)


def test_a_perfect_critic_sees_no_surprise():
    # Rewards of 1 forever with gamma 0.5 are worth 1 + 0.5 + 0.25 + ... = 2
    # from any step, so a critic that says 2 everywhere is exactly right.
    rollout = one_game([1, 1, 1], values=[2, 2, 2], dones=[0, 0, 0], last_value=2.0)

    advantages, _ = compute_advantages(rollout, gamma=0.5, lam=0.95)

    assert torch.allclose(advantages, torch.zeros_like(advantages))
