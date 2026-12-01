"""Train a dog and a learning squirrel, taking turns.

Round 0: the dog learns against scripted squirrels.
Each round after: the squirrel learns against the latest dog, then the dog
learns against that squirrel. Whoever isn't learning is frozen, so to the
learner it's just part of the game.

Run from the project folder with, for example:
    uv run python scripts/train_rounds.py --game recall --trees --rounds 2
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from recall_fetch.envs.fetch import FetchEnv
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.envs.render import save_grid_gif
from recall_fetch.envs.squirrel import SquirrelEnv, policy_controller
from recall_fetch.recording import play_episode

GAMES = {"recall": RecallEnv, "fetch": FetchEnv}
ENV_COUNT = 8
EVALUATION_EPISODES = 200
FIRST_EVALUATION_SEED = 100_000


def as_policy(model: PPO):
    """Turn a trained model into a function from observation to action."""
    def policy(observation: np.ndarray) -> int:
        action, _ = model.predict(observation, deterministic=False)
        return int(action)

    return policy


def make_dog_env(game, env_kwargs, squirrel_model, max_steps=None):
    """Create the dog's game, with squirrels moved by squirrel_model if given."""
    kwargs = dict(env_kwargs, squirrels=True)
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    env = game(**kwargs)
    if squirrel_model is not None:
        env.squirrel_controller = policy_controller(as_policy(squirrel_model))
    return env


def train(model_or_none, make_env, steps, seed, tensorboard_name):
    """Train a new PPO model, or continue training an existing one."""
    env = make_vec_env(make_env, n_envs=ENV_COUNT, seed=seed)
    if model_or_none is None:
        model = PPO("MlpPolicy", env, seed=seed, device="cpu",
                    tensorboard_log="runs/tensorboard", verbose=0)
    else:
        model = model_or_none
        model.set_env(env)
    model.learn(total_timesteps=steps, tb_log_name=tensorboard_name, reset_num_timesteps=False)
    return model


def evaluate_dog(game, env_kwargs, dog_model, squirrel_model) -> str:
    """Score the dog: success rate and squirrels caught per episode."""
    env = make_dog_env(game, env_kwargs, squirrel_model)
    policy = as_policy(dog_model)
    successes, catches = 0, []
    for episode in range(EVALUATION_EPISODES):
        observation, _ = env.reset(seed=FIRST_EVALUATION_SEED + episode)
        while True:
            observation, _, done, cut_off, info = env.step(policy(observation))
            if done or cut_off:
                break
        successes += info["reached_owner"] and info.get("has_ball", True)
        catches.append(info["squirrels_caught"])
    return f"dog success {successes / EVALUATION_EPISODES:.1%}, catches per episode {np.mean(catches):.2f}"


def evaluate_squirrel(game_name, env_kwargs, dog_model, squirrel_model) -> str:
    """Score the learning squirrel: how often it escapes or is caught."""
    env = SquirrelEnv(game_name, as_policy(dog_model), as_policy(squirrel_model), **env_kwargs)
    policy = as_policy(squirrel_model)
    escaped = caught = 0
    for episode in range(EVALUATION_EPISODES):
        observation, _ = env.reset(seed=FIRST_EVALUATION_SEED + episode)
        while True:
            observation, _, done, cut_off, info = env.step(policy(observation))
            if done or cut_off:
                break
        escaped += info["squirrel_escaped"]
        caught += info["caught"]
    return (f"squirrel escaped {escaped / EVALUATION_EPISODES:.1%}, "
            f"caught {caught / EVALUATION_EPISODES:.1%}")


def save_round_gif(game, env_kwargs, dog_model, squirrel_model, path, title) -> None:
    """Save a 4-seed grid GIF of the dog against the current squirrels."""
    env = make_dog_env(game, env_kwargs, squirrel_model, max_steps=300)
    policy = as_policy(dog_model)
    episodes = []
    for seed in (1, 2, 3, 4):
        torch.manual_seed(seed)
        episodes.append(play_episode(env, policy, seed))
    save_grid_gif(episodes, path, title)


def main() -> None:
    """Run round 0, then the requested number of turn-taking rounds."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", choices=GAMES, default="recall")
    parser.add_argument("--trees", action="store_true")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--first-dog-steps", type=int, default=500_000)
    parser.add_argument("--dog-steps", type=int, default=300_000)
    parser.add_argument("--squirrel-steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    game = GAMES[args.game]
    env_kwargs = {"trees": True} if args.trees else {}
    name = f"rounds_{args.game}{'_trees' if args.trees else ''}"
    model_dir = Path("runs/models") / name
    render_dir = Path("runs/renders") / name
    model_dir.mkdir(parents=True, exist_ok=True)

    print("round 0: dog vs scripted squirrels", flush=True)
    dog = train(None, lambda: make_dog_env(game, env_kwargs, None),
                args.first_dog_steps, args.seed, f"{name}_dog")
    dog.save(model_dir / "dog_round0")
    save_round_gif(game, env_kwargs, dog, None, render_dir / "round0.gif",
                   "round 0: dog vs scripted squirrels")
    print("  " + evaluate_dog(game, env_kwargs, dog, None), flush=True)

    squirrel = None
    for round_number in range(1, args.rounds + 1):
        print(f"round {round_number}: squirrel learns", flush=True)
        dog_policy = as_policy(dog)
        others = as_policy(squirrel) if squirrel is not None else None
        squirrel = train(
            squirrel,
            lambda: SquirrelEnv(args.game, dog_policy, others, **env_kwargs),
            args.squirrel_steps, args.seed + round_number, f"{name}_squirrel",
        )
        squirrel.save(model_dir / f"squirrel_round{round_number}")
        print("  " + evaluate_squirrel(args.game, env_kwargs, dog, squirrel), flush=True)

        print(f"round {round_number}: dog learns", flush=True)
        frozen_squirrel = squirrel
        dog = train(dog, lambda: make_dog_env(game, env_kwargs, frozen_squirrel),
                    args.dog_steps, args.seed + round_number, f"{name}_dog")
        dog.save(model_dir / f"dog_round{round_number}")
        save_round_gif(game, env_kwargs, dog, squirrel, render_dir / f"round{round_number}.gif",
                       f"round {round_number}: dog vs learned squirrels")
        print("  " + evaluate_dog(game, env_kwargs, dog, squirrel), flush=True)


if __name__ == "__main__":
    main()
