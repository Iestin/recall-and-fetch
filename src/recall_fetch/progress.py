"""Snapshots of a dog's progress during Stable-Baselines3 training."""

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback

from .envs.fetch import FetchEnv
from .envs.recall import RecallEnv
from .envs.render import save_episode_gif, save_grid_gif, save_montage_gif
from .recording import Episode, play_episode


class ProgressGifCallback(BaseCallback):
    """Every so many training steps, record GIFs of the dog as it is so far.

    Each snapshot plays one episode on each seed and saves:
      - step_<steps>.gif: the first seed on its own
      - grid_step_<steps>.gif: all the seeds side by side

    When training ends, montage.gif plays the first seed's episode from every
    snapshot in order, showing the same layout at each stage of training.

    The snapshot episodes are separate from training: the dog doesn't learn
    from them.
    """

    def __init__(
        self,
        make_env: Callable[[int], RecallEnv | FetchEnv],
        every_steps: int,
        output_dir: str | Path,
        seeds: Sequence[int] = (1, 2, 3, 4),
        max_episode_steps: int = 300,
    ) -> None:
        """Set up the callback.

        Args:
            make_env: Creates the game to play snapshots in, given the most
                steps an episode may run, e.g. lambda n: RecallEnv(max_steps=n).
            every_steps: Training steps between snapshots.
            output_dir: Folder for the GIFs. Missing folders are created.
            seeds: The layouts to play at each snapshot. The first one is used
                for the single GIFs and the montage.
            max_episode_steps: The longest a snapshot episode may run, so a
                dog stuck in a loop doesn't make a GIF thousands of frames long.
        """
        super().__init__()
        self.make_env = make_env
        self.every_steps = every_steps
        self.output_dir = Path(output_dir)
        self.seeds = list(seeds)
        self.max_episode_steps = max_episode_steps

        self.next_snapshot = 0
        self.montage_episodes: list[Episode] = []
        self.montage_titles: list[str] = []

    def _on_training_start(self) -> None:
        """Snapshot the untrained dog, as the starting point."""
        self._snapshot()

    def _on_step(self) -> bool:
        """Snapshot when enough training steps have passed since the last one.

        Returns:
            True, to let training continue.
        """
        # num_timesteps counts every copy of the game, so it grows by several
        # at a time and can jump past an exact multiple; >= catches that.
        if self.num_timesteps >= self.next_snapshot:
            self._snapshot()
        return True

    def _on_training_end(self) -> None:
        """Snapshot the final dog, then save the montage of every snapshot."""
        if self.montage_titles[-1] != self._title():
            self._snapshot()

        save_montage_gif(
            self.montage_episodes, self.montage_titles, self.output_dir / "montage.gif"
        )

    def _snapshot(self) -> None:
        """Play the snapshot episodes with the current dog and save their GIFs."""
        env = self.make_env(self.max_episode_steps)

        def choose_action(observation):
            action, _ = self.model.predict(observation, deterministic=False)
            return int(action)

        # The dog's random action choices come from PyTorch's generator, which
        # training also uses. Its state is saved and restored around the
        # snapshot, so taking snapshots doesn't change how training goes, and
        # seeding it per episode makes each snapshot repeatable.
        training_rng_state = torch.get_rng_state()
        episodes = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            episodes.append(play_episode(env, choose_action, seed))
        torch.set_rng_state(training_rng_state)

        name = f"step_{self.num_timesteps:07d}"
        title = self._title()
        save_episode_gif(episodes[0], self.output_dir / f"{name}.gif", f"{title} (seed {self.seeds[0]})")
        save_grid_gif(episodes, self.output_dir / f"grid_{name}.gif", title)

        self.montage_episodes.append(episodes[0])
        self.montage_titles.append(title)
        self.next_snapshot = self.num_timesteps + self.every_steps

        outcomes = ", ".join(episode.outcome for episode in episodes)
        print(f"snapshot at {self.num_timesteps:,} steps: {outcomes}")

    def _title(self) -> str:
        """Return the title for a snapshot taken now."""
        return f"after {self.num_timesteps:,} training steps"
