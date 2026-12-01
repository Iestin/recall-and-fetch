"""Measure how well trained (or random) dogs play, over many episodes.

Run from the project folder with, for example:
    uv run python scripts/evaluate.py --game fetch --model runs/models/sb3_fetch_500k*.zip

Several models print one row each, then a summary across them: the mean, and
the spread from the worst to the best run.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from recall_fetch.ppo.trainer import PPOAgent

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.recall import RecallEnv

GAMES = {"recall": RecallEnv, "fetch": FetchEnv}

# Evaluation layouts start far from the seeds training starts from, so no
# evaluation episode begins in a layout the dog was trained on.
FIRST_EVALUATION_SEED = 100_000


def evaluate(env, choose_action, episodes: int) -> dict:
    """Play many episodes and summarize how they went.

    Args:
        env: The environment to play in.
        choose_action: Picks the action for an observation.
        episodes: How many episodes to play.

    Returns:
        "success": share of episodes that completed the task (reached the
        owner, with the ball in Fetch); "mean_reward"; "median_steps";
        "catches_per_episode", squirrels caught on average; and "outcomes",
        a count of each way episodes ended.
    """
    outcomes = Counter()
    rewards, lengths, catches = [], [], []

    for episode in range(episodes):
        observation, _ = env.reset(seed=FIRST_EVALUATION_SEED + episode)
        total = 0.0
        while True:
            observation, reward, terminated, truncated, info = env.step(choose_action(observation))
            total += reward
            if terminated or truncated:
                break

        succeeded = info["reached_owner"] and info.get("has_ball", True)
        catches.append(info.get("squirrels_caught", 0))
        if succeeded:
            outcomes["success"] += 1
        elif info["reached_owner"]:
            outcomes["owner without ball"] += 1
        elif info["left_field"]:
            outcomes["walked off"] += 1
        else:
            outcomes["step limit"] += 1
        rewards.append(total)
        lengths.append(info["steps"])

    return {
        "success": outcomes["success"] / episodes,
        "mean_reward": float(np.mean(rewards)),
        "median_steps": float(np.median(lengths)),
        "catches_per_episode": float(np.mean(catches)),
        "outcomes": outcomes,
    }


def load_model(path: str):
    """Load a saved model: ours (.pt) or Stable-Baselines3's (.zip).

    Both have the same predict(), so the rest of the script treats them alike.
    """
    if str(path).endswith(".pt"):
        return PPOAgent.load(path)
    return PPO.load(path, device="cpu")

def main() -> None:
    """Evaluate each model given, print a row per model, then a summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=GAMES, default="recall")
    parser.add_argument("--auto-pickup", action="store_true", help="Fetch only; must match training")
    parser.add_argument("--model", nargs="*", default=[], help="saved models; none = a random dog")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--trees", action="store_true", help="add 0-5 trees each episode")
    parser.add_argument("--squirrels", action="store_true", help="add 0-3 squirrels each episode")
    parser.add_argument("--drop", action="store_true", help="Fetch only: give the dog a drop-ball action")
    parser.add_argument(
        "--no-stay",
        action="store_true",
        help="no stand-still action, as in 2018; needed for models trained before it existed",
    )
    args = parser.parse_args()

    env_kwargs = {"pickup_action": False} if args.auto_pickup else {}
    if args.drop:
        env_kwargs["drop_action"] = True
    if args.trees:
        env_kwargs["trees"] = True
    if args.squirrels:
        env_kwargs["squirrels"] = True
    if args.no_stay:
        env_kwargs["stay_action"] = False
    env = GAMES[args.game](**env_kwargs)

    # Seeding PyTorch makes the models' sampled actions, and so the results,
    # the same every time the command is run.
    torch.manual_seed(0)
    env.action_space.seed(0)

    results = []
    for path in args.model or [None]:
        if path is None:
            name = "random"

            def choose_action(observation):
                return env.action_space.sample()
        else:
            name = Path(path).stem
            model = load_model(path)

            def choose_action(observation, model=model):
                action, _ = model.predict(observation, deterministic=False)
                return int(action)

        result = evaluate(env, choose_action, args.episodes)
        results.append(result)
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(result["outcomes"].items()))
        print(
            f"{name:35s} success {result['success']:6.1%}  reward {result['mean_reward']:7.2f}  "
            f"median steps {result['median_steps']:5.0f}  "
            f"catches {result['catches_per_episode']:.2f}  ({outcomes})"
        )

    if len(results) > 1:
        success = [r["success"] for r in results]
        reward = [r["mean_reward"] for r in results]
        print(
            f"{'across ' + str(len(results)) + ' runs':35s} "
            f"success {np.mean(success):6.1%} (worst {min(success):.1%}, best {max(success):.1%})  "
            f"reward {np.mean(reward):.2f} (worst {min(reward):.2f}, best {max(reward):.2f})"
        )


if __name__ == "__main__":
    main()
