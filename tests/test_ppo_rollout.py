import torch

from recall_fetch.envs.recall import RecallEnv
from recall_fetch.ppo.networks import ActorCritic
from recall_fetch.ppo.rollout import Collector

GAMES = 3
STEPS = 50


def make_collector(max_steps=5000):
    envs = [RecallEnv(max_steps=max_steps) for _ in range(GAMES)]
    model = ActorCritic(envs[0].observation_space.shape[0], envs[0].action_space.n)
    return Collector(envs, seed=0), model


def test_every_array_has_a_row_per_step_and_a_column_per_game():
    collector, model = make_collector()

    rollout, _ = collector.collect(model, STEPS, gamma=0.99)

    for array in (rollout.actions, rollout.log_probs, rollout.values, rollout.rewards, rollout.dones):
        assert array.shape == (STEPS, GAMES)
    assert rollout.observations.shape == (STEPS, GAMES, 60)
    assert rollout.last_values.shape == (GAMES,)


def test_log_probs_match_the_actions_taken():
    collector, model = make_collector()

    rollout, _ = collector.collect(model, STEPS, gamma=0.99)

    recomputed = model.distribution(rollout.observations).log_prob(rollout.actions)
    assert torch.allclose(recomputed, rollout.log_probs, atol=1e-5)


def test_finished_episodes_are_recorded_and_games_restart():
    collector, model = make_collector(max_steps=10)

    rollout, finished = collector.collect(model, STEPS, gamma=0.99)

    assert len(finished) == int(rollout.dones.sum())
    assert all(1 <= record.length <= 10 for record in finished)


def test_play_continues_between_calls():
    collector, model = make_collector()
    collector.collect(model, STEPS, gamma=0.99)
    left_off = collector.observations.copy()

    rollout, _ = collector.collect(model, STEPS, gamma=0.99)

    assert torch.allclose(rollout.observations[0], torch.as_tensor(left_off))


def test_truncated_episodes_get_their_future_value():
    collector, model = make_collector(max_steps=1)

    rollout, _ = collector.collect(model, 1, gamma=0.99)

    # Every game is cut off after one step. A plain step reward is -1/5000,
    # so anything else means the critic's estimate was added (or the dog
    # happened to end the episode by the rules on its very first step).
    assert rollout.dones.all()
    assert (rollout.rewards != -1 / 5000).any()
