"""Training: play, score, learn, repeat."""

import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .advantages import compute_advantages
from .loss import ppo_loss
from .networks import ActorCritic
from .rollout import Collector


@dataclass
class PPOConfig:
    """Training settings. The defaults match Stable-Baselines3's PPO.

    Attributes:
        env_count: Copies of the game played side by side.
        steps_per_rollout: Steps played in each game before each round of learning.
        batch_size: Steps per small batch within a round of learning.
        epochs: Passes over the round's steps. Reusing each step several
            times is what the clipping makes safe.
        learning_rate: How big each nudge to the weights is.
        gamma: Discount for future rewards.
        lam: How far ahead advantages look (GAE's lambda).
        clip: How far the probability ratio may move from 1 per round.
        value_weight: How much the critic's error counts in the loss.
        entropy_weight: How much keeping actions random is rewarded.
        max_grad_norm: Cap on the size of one nudge (see train()).
    """

    env_count: int = 8
    steps_per_rollout: int = 2048
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    max_grad_norm: float = 0.5


class PPOAgent:
    """A trained (or training) dog: its networks plus how to use and save them.

    predict() matches Stable-Baselines3's, so the same recording and
    evaluation code works with either.

    Attributes:
        model: The actor and critic.
    """

    def __init__(self, model: ActorCritic) -> None:
        """Wrap a model."""
        self.model = model

    def predict(self, observation: np.ndarray, deterministic: bool = False) -> tuple[int, None]:
        """Pick an action for one observation.

        Args:
            observation: What the dog sees.
            deterministic: True takes the most likely action instead of sampling.

        Returns:
            The action, and None (where SB3 returns extra state we don't use).
        """
        with torch.no_grad():
            distribution = self.model.distribution(torch.as_tensor(observation, dtype=torch.float32))
            action = distribution.probs.argmax() if deterministic else distribution.sample()
        return int(action), None

    def save(self, path: str | Path) -> None:
        """Save the networks' weights and sizes to a file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        first_layer = self.model.actor[0]
        last_layer = self.model.actor[-1]
        # int() turns NumPy numbers (Gymnasium's action counts are NumPy
        # integers) into plain ones: the safe loader only accepts plain types.
        torch.save(
            {
                "observation_size": int(first_layer.in_features),
                "action_count": int(last_layer.out_features),
                "weights": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "PPOAgent":
        """Load an agent saved with save()."""
        saved = torch.load(path, weights_only=True)
        model = ActorCritic(saved["observation_size"], saved["action_count"])
        model.load_state_dict(saved["weights"])
        return cls(model)


def train(
    make_env: Callable[[], gym.Env],
    total_steps: int,
    config: PPOConfig = PPOConfig(),
    seed: int = 0,
    log_dir: str | Path | None = None,
    on_round_end: Callable[[int, PPOAgent], None] | None = None,
) -> PPOAgent:
    """Train a new dog with PPO.

    Each round: play (collect a rollout), score (advantages), then learn
    (several passes over the steps in small shuffled batches).

    Args:
        make_env: Creates one copy of the game.
        total_steps: Steps to play in total, across all copies.
        config: Training settings.
        seed: Seeds the networks' starting weights, the sampling, and the games.
        log_dir: Folder for TensorBoard logs, or None for no logs.
        on_round_end: Called after each round with the steps so far and the
            agent, e.g. to save snapshots.

    Returns:
        The trained agent.
    """
    torch.manual_seed(seed)
    envs = [make_env() for _ in range(config.env_count)]
    model = ActorCritic(envs[0].observation_space.shape[0], envs[0].action_space.n)
    agent = PPOAgent(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    collector = Collector(envs, seed)

    writer = None
    if log_dir is not None:
        # Imported here so training without logs doesn't need TensorBoard.
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(log_dir))

    # The last 100 finished episodes, for the progress numbers, as SB3 does.
    recent = deque(maxlen=100)
    steps_done = 0
    started = time.time()

    while steps_done < total_steps:
        # Play.
        rollout, finished = collector.collect(model, config.steps_per_rollout, config.gamma)
        steps_done += config.steps_per_rollout * config.env_count
        recent.extend(finished)

        # Score.
        advantages, returns = compute_advantages(rollout, config.gamma, config.lam)

        # Learn. Flatten (steps, games) into one long list of steps first.
        observations = rollout.observations.flatten(0, 1)
        actions = rollout.actions.flatten()
        old_log_probs = rollout.log_probs.flatten()
        advantages = advantages.flatten()
        returns = returns.flatten()
        count = len(actions)

        round_stats = []
        for _ in range(config.epochs):
            # A fresh shuffle each pass, so the small batches mix steps from
            # different moments and games.
            order = torch.randperm(count)
            for start in range(0, count, config.batch_size):
                batch = order[start:start + config.batch_size]
                loss, stats = ppo_loss(
                    model, observations[batch], actions[batch], old_log_probs[batch],
                    advantages[batch], returns[batch],
                    config.clip, config.value_weight, config.entropy_weight,
                )
                optimizer.zero_grad()
                loss.backward()
                # Caps the total size of one nudge to the weights. An unusual
                # batch can otherwise produce a huge nudge that undoes
                # learning; SB3 does the same.
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                round_stats.append(stats)

        # Log.
        averages = {key: float(np.mean([s[key] for s in round_stats])) for key in round_stats[0]}
        if recent:
            averages["ep_rew_mean"] = float(np.mean([e.total_reward for e in recent]))
            averages["ep_len_mean"] = float(np.mean([e.length for e in recent]))
        if writer is not None:
            # Same names as SB3's logs, so both appear side by side in TensorBoard.
            for key, value in averages.items():
                group = "rollout" if key.startswith("ep_") else "train"
                writer.add_scalar(f"{group}/{key}", value, steps_done)
        speed = steps_done / (time.time() - started)
        print(
            f"{steps_done:>9,} steps  reward {averages.get('ep_rew_mean', float('nan')):8.3f}  "
            f"length {averages.get('ep_len_mean', float('nan')):7.1f}  "
            f"entropy {averages['entropy']:.3f}  clipped {averages['clip_fraction']:.2f}  "
            f"({speed:,.0f} steps/s)",
            flush=True,
        )

        if on_round_end is not None:
            on_round_end(steps_done, agent)

    if writer is not None:
        writer.close()
    return agent


def config_as_text(config: PPOConfig) -> str:
    """Return the settings as one readable line, for logs."""
    return ", ".join(f"{key}={value}" for key, value in asdict(config).items())
