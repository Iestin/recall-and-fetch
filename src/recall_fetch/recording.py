"""Playing Recall or Fetch episodes and recording everything needed to draw them."""

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .envs.fetch import FetchEnv
from .envs.field import Field
from .envs.recall import RecallEnv


@dataclass
class Episode:
    """A recorded episode: one entry per frame, starting before the first step.

    Attributes:
        seed: The seed the episode was reset with, which sets its layout.
        frames: A separate snapshot of the field at each frame.
        stats: The stats to show under each frame, as name to text.
        ray_readings: The dog's ray readings at each frame, shaped
            (RAY_COUNT, slots).
        outcome: How the episode ended, in words.
        total_reward: The sum of all the episode's rewards.
    """

    seed: int
    frames: list[Field]
    stats: list[dict[str, str]]
    ray_readings: list[np.ndarray]
    outcome: str
    total_reward: float


def play_episode(
    env: RecallEnv | FetchEnv, choose_action: Callable[[np.ndarray], int], seed: int
) -> Episode:
    """Play one episode from start to finish and record it.

    Args:
        env: The environment to play in. Its max_steps sets the longest the
            episode can run.
        choose_action: Picks the action for an observation: a trained model,
            or random choices.
        seed: Seed for the episode's layout.

    Returns:
        The recorded episode.
    """
    observation, info = env.reset(seed=seed)
    total_reward = 0.0

    # The field changes in place, so each frame must be a separate copy.
    # Appending env.field itself would record the same object every time.
    frames = [copy.deepcopy(env.field)]
    stats = [_frame_stats(info, total_reward)]
    ray_readings = [env.ray_readings()]

    while True:
        observation, reward, terminated, truncated, info = env.step(choose_action(observation))
        total_reward += reward

        frames.append(copy.deepcopy(env.field))
        stats.append(_frame_stats(info, total_reward))
        ray_readings.append(env.ray_readings())

        if terminated or truncated:
            break

    outcome = _outcome(info)
    stats[-1]["outcome"] = outcome

    return Episode(seed, frames, stats, ray_readings, outcome, total_reward)


def _outcome(info: dict) -> str:
    """Describe how an episode ended, from its last info dict."""
    if info["reached_owner"]:
        if "has_ball" not in info:
            return "reached the owner"
        return "brought the ball" if info["has_ball"] else "reached the owner without the ball"
    if info["left_field"]:
        return "walked off the field"
    return "hit the step limit"


def _frame_stats(info: dict, total_reward: float) -> dict[str, str]:
    """Format the stats shown under one frame.

    Args:
        info: The environment's info dict for this frame.
        total_reward: Sum of the rewards so far.

    Returns:
        Stat names mapped to their values as text. Fetch adds whether the dog
        has the ball.
    """
    stats = {
        "steps": str(info["steps"]),
        "total reward": f"{total_reward:.4f}",
        "distance to owner": f"{info['distance_to_owner']:.1f}",
    }
    if "has_ball" in info:
        stats["has ball"] = "yes" if info["has_ball"] else "no"
    if "squirrels_caught" in info:
        stats["squirrels caught"] = str(info["squirrels_caught"])
    return stats
