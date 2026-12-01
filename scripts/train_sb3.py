"""Train Stable-Baselines3's PPO on Recall or Fetch.

This is the sanity check from the plan: if a well-tested PPO can't learn a
game, the problem is in the game, not in our own PPO.

Run from the project folder with, for example:
    uv run python scripts/train_sb3.py --game recall
    uv run python scripts/train_sb3.py --game fetch --steps 2000000

Watch progress with:
    uv run tensorboard --logdir runs/tensorboard
"""

import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.progress import ProgressGifCallback

GAMES = {"recall": RecallEnv, "fetch": FetchEnv}

# Several copies of the game run side by side, so each round of learning sees
# more varied episodes and training goes faster.
ENV_COUNT = 8

TENSORBOARD_DIR = "runs/tensorboard"


def main() -> None:
    """Train the model, logging to TensorBoard and recording progress GIFs, and save it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=GAMES, default="recall")
    parser.add_argument("--steps", type=int, default=500_000, help="training steps")
    parser.add_argument(
        "--auto-pickup",
        action="store_true",
        help="Fetch only: pick the ball up on contact (3 actions, as in 2018) "
        "instead of with a pickup action",
    )
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=50_000,
        help="training steps between progress GIFs; 0 turns them off",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seeds the network's starting weights and the games; "
        "different seeds show how much results vary from run to run",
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

    game = GAMES[args.game]
    env_kwargs = {"pickup_action": False} if args.auto_pickup else {}
    if args.drop:
        env_kwargs["drop_action"] = True
    if args.trees:
        env_kwargs["trees"] = True
    if args.squirrels:
        env_kwargs["squirrels"] = True
    if args.no_stay:
        env_kwargs["stay_action"] = False

    steps_label = f"{args.steps // 1_000_000}m" if args.steps % 1_000_000 == 0 else f"{args.steps // 1000}k"
    pickup_label = "_autopickup" if args.auto_pickup else ""
    pickup_label += "_drop" if args.drop else ""
    pickup_label += "_trees" if args.trees else ""
    pickup_label += "_squirrels" if args.squirrels else ""
    pickup_label += "_nostay" if args.no_stay else ""
    # Seed 0 keeps the original run names, so earlier runs aren't renamed.
    seed_label = f"_seed{args.seed}" if args.seed else ""
    run_name = f"sb3_{args.game}{pickup_label}_{steps_label}{seed_label}"

    env = make_vec_env(game, n_envs=ENV_COUNT, seed=args.seed, env_kwargs=env_kwargs)

    # MlpPolicy is a plain neural network suited to a flat list of numbers
    # like the ray readings. A network this small trains faster on the CPU
    # than on a GPU, where copying data back and forth costs more than it saves.
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        device="cpu",
        tensorboard_log=TENSORBOARD_DIR,
        verbose=1,
    )

    progress = None
    if args.snapshot_every:
        progress = ProgressGifCallback(
            make_env=lambda max_steps: game(max_steps=max_steps, **env_kwargs),
            every_steps=args.snapshot_every,
            output_dir=f"runs/renders/progress/{run_name}",
        )
    model.learn(total_timesteps=args.steps, tb_log_name=run_name, callback=progress)

    model_path = f"runs/models/{run_name}"
    model.save(model_path)
    print(f"saved {model_path}.zip")


if __name__ == "__main__":
    main()
