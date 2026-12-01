"""Train our own PPO on CartPole, Recall or Fetch.

Run from the project folder with, for example:
    uv run python scripts/train_ppo.py --game cartpole --steps 200000
    uv run python scripts/train_ppo.py --game recall

Watch progress with:
    uv run tensorboard --logdir runs/tensorboard
"""

import argparse

import gymnasium as gym

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.ppo.trainer import PPOConfig, config_as_text, train

GAMES = {
    "cartpole": lambda **kwargs: gym.make("CartPole-v1"),
    "recall": RecallEnv,
    "fetch": FetchEnv,
}


def main() -> None:
    """Train, log to TensorBoard, and save the agent."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=GAMES, default="cartpole")
    parser.add_argument("--steps", type=int, default=500_000, help="training steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trees", action="store_true", help="Recall/Fetch: add trees")
    parser.add_argument("--squirrels", action="store_true", help="Recall/Fetch: add squirrels")
    parser.add_argument("--no-stay", action="store_true", help="Recall/Fetch: no stand-still action")
    args = parser.parse_args()

    env_kwargs = {}
    if args.trees:
        env_kwargs["trees"] = True
    if args.squirrels:
        env_kwargs["squirrels"] = True
    if args.no_stay:
        env_kwargs["stay_action"] = False

    steps_label = f"{args.steps // 1_000_000}m" if args.steps % 1_000_000 == 0 else f"{args.steps // 1000}k"
    extras = "".join(f"_{name}" for name in ("trees", "squirrels", "no_stay") if getattr(args, name))
    seed_label = f"_seed{args.seed}" if args.seed else ""
    run_name = f"ours_{args.game}{extras}_{steps_label}{seed_label}"

    config = PPOConfig()
    print(f"{run_name}: {config_as_text(config)}", flush=True)

    agent = train(
        lambda: GAMES[args.game](**env_kwargs),
        args.steps,
        config,
        seed=args.seed,
        log_dir=f"runs/tensorboard/{run_name}",
    )
    path = f"runs/models/{run_name}.pt"
    agent.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
