"""Collecting experience: the dog plays, and every step is written down."""

from collections.abc import Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from .networks import ActorCritic


@dataclass
class Rollout:
    """Everything that happened over a stretch of play, in several games at once.

    Every array has shape (steps, games): row t is step t, column g is game g.

    Attributes:
        observations: What the dog saw before acting, shape (steps, games, size).
        actions: The action it took.
        log_probs: The log of that action's probability when it was taken.
        values: The critic's expected future reward, before acting.
        rewards: The reward that followed.
        dones: 1.0 where the episode ended after this step, else 0.0.
        last_values: The critic's value for the observation after the last
            step, shape (games,): where each game was left when play stopped.
    """

    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    last_values: torch.Tensor


@dataclass
class EpisodeRecord:
    """One finished episode, for logging progress."""

    total_reward: float
    length: int


class Collector:
    """Plays several copies of a game side by side and records what happens.

    It keeps each game's current observation between calls, so play picks up
    where it stopped, like SB3's parallel games.

    Attributes:
        envs: The games.
        observations: The current observation of each game.
    """

    def __init__(self, envs: Sequence[gym.Env], seed: int) -> None:
        """Start every game.

        Args:
            envs: The games, all the same kind.
            seed: Seeds the games; game g starts from seed + g.
        """
        self.envs = list(envs)
        self.observations = np.stack(
            [env.reset(seed=seed + g)[0] for g, env in enumerate(self.envs)]
        )
        self._episode_rewards = np.zeros(len(self.envs))
        self._episode_lengths = np.zeros(len(self.envs), dtype=int)

    def collect(
        self, model: ActorCritic, steps: int, gamma: float
    ) -> tuple[Rollout, list[EpisodeRecord]]:
        """Play `steps` steps in every game with the current model.

        Args:
            model: The dog's brain, used to pick actions and value situations.
            steps: Steps to play per game.
            gamma: The discount factor (see the advantages step). Needed here
                for episodes cut off by the step limit (truncated).

        Returns:
            The rollout, and a record of every episode that finished.
        """
        game_count = len(self.envs)
        size = self.observations.shape[1]
        observations = torch.zeros(steps, game_count, size)
        actions = torch.zeros(steps, game_count, dtype=torch.long)
        log_probs = torch.zeros(steps, game_count)
        values = torch.zeros(steps, game_count)
        rewards = torch.zeros(steps, game_count)
        dones = torch.zeros(steps, game_count)
        finished = []

        # no_grad: playing only uses the networks, it doesn't train them, so
        # PyTorch needn't keep track of how to adjust the weights. Faster.
        with torch.no_grad():
            for t in range(steps):
                current = torch.as_tensor(self.observations, dtype=torch.float32)
                distribution = model.distribution(current)
                action = distribution.sample()

                observations[t] = current
                actions[t] = action
                log_probs[t] = distribution.log_prob(action)
                values[t] = model.value(current)

                for g, env in enumerate(self.envs):
                    next_observation, reward, terminated, truncated, _ = env.step(int(action[g]))
                    self._episode_rewards[g] += reward
                    self._episode_lengths[g] += 1

                    # A cut-off episode isn't over by the game's rules: the dog
                    # just stopped being watched. Its future still has value,
                    # so the critic's estimate of it is folded into the last
                    # reward, the same trick SB3 uses.
                    if truncated and not terminated:
                        future = model.value(torch.as_tensor(next_observation, dtype=torch.float32))
                        reward += gamma * future.item()

                    rewards[t, g] = reward
                    dones[t, g] = float(terminated or truncated)

                    if terminated or truncated:
                        finished.append(EpisodeRecord(
                            float(self._episode_rewards[g]), int(self._episode_lengths[g])
                        ))
                        self._episode_rewards[g] = 0.0
                        self._episode_lengths[g] = 0
                        next_observation, _ = env.reset()
                    self.observations[g] = next_observation

            last_values = model.value(torch.as_tensor(self.observations, dtype=torch.float32))

        rollout = Rollout(observations, actions, log_probs, values, rewards, dones, last_values)
        return rollout, finished
