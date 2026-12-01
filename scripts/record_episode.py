"""Play one Recall or Fetch episode and save it as a GIF, with a random or trained dog.

Run from the project folder, for a random dog:
    uv run python scripts/record_episode.py --game fetch

or a trained one:
    uv run python scripts/record_episode.py --model runs/models/sb3_recall_500k.zip

Use the same --seed for two GIFs to compare dogs on the same starting layout.
"""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO

from recall_fetch.ppo.trainer import PPOAgent

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.envs.render import save_episode_gif
from recall_fetch.recording import play_episode

GAMES = {"recall": RecallEnv, "fetch": FetchEnv}
OUTPUT_DIR = "runs/renders"


def load_model(path: str):
    """Load a saved model: ours (.pt) or Stable-Baselines3's (.zip).

    Both have the same predict(), so the rest of the script treats them alike.
    """
    if str(path).endswith(".pt"):
        return PPOAgent.load(path)
    return PPO.load(path, device="cpu")

def main() -> None:
    """Play one episode, print how it ended, and save it as a GIF."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=GAMES, default="recall")
    parser.add_argument(
        "--auto-pickup",
        action="store_true",
        help="Fetch only: pick the ball up on contact; must match how the model was trained",
    )
    parser.add_argument("--model", help="a saved Stable-Baselines3 model; omit for a random dog")
    parser.add_argument("--seed", type=int, default=1, help="which starting layout to use")
    parser.add_argument("--max-steps", type=int, default=500, help="steps before the GIF stops")
    parser.add_argument("--rays", action="store_true", help="draw the dog's rays")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="always take the model's most likely action instead of sampling, "
        "as it did in training (can get stuck turning back and forth)",
    )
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
    env = GAMES[args.game](max_steps=args.max_steps, **env_kwargs)

    if args.model:
        model = load_model(args.model)
        label = Path(args.model).stem

        def choose_action(observation):
            action, _ = model.predict(observation, deterministic=args.deterministic)
            return int(action)

        # The model's sampled actions come from PyTorch's random generator, so
        # seeding it makes the same command give the same GIF.
        torch.manual_seed(args.seed)
    else:
        extras = "".join(f"_{name}" for name in ("drop", "trees", "squirrels") if getattr(args, name))
        label = f"random_{args.game}{extras}"
        env.action_space.seed(args.seed)

        def choose_action(observation):
            return env.action_space.sample()

    episode = play_episode(env, choose_action, args.seed)
    steps = len(episode.frames) - 1
    print(f"{steps} steps, total reward {episode.total_reward:.4f}, {episode.outcome}")

    suffix = "_deterministic" if args.deterministic else ""
    output = f"{OUTPUT_DIR}/{label}{suffix}_seed{args.seed}.gif"
    save_episode_gif(episode, output, f"{label} (seed {args.seed})", show_rays=args.rays)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
