import gymnasium as gym
import numpy as np
import torch

from recall_fetch.envs.recall import RecallEnv
from recall_fetch.ppo.networks import ActorCritic
from recall_fetch.ppo.trainer import PPOAgent, PPOConfig, train

TINY = PPOConfig(env_count=2, steps_per_rollout=64, batch_size=32, epochs=2)


def test_save_and_load_give_the_same_agent(tmp_path):
    # Gymnasium's action counts are NumPy integers: saving must still load safely.
    agent = PPOAgent(ActorCritic(60, np.int64(4)))
    path = tmp_path / "dog.pt"

    agent.save(path)
    loaded = PPOAgent.load(path)

    observation = torch.rand(60)
    assert torch.allclose(agent.model.distribution(observation).probs,
                          loaded.model.distribution(observation).probs)


def test_predict_returns_a_valid_action():
    agent = PPOAgent(ActorCritic(60, 4))

    action, _ = agent.predict(np.random.rand(60).astype(np.float32))

    assert 0 <= action < 4


def test_training_runs_and_calls_back_each_round():
    rounds = []

    agent = train(lambda: RecallEnv(), total_steps=256, config=TINY,
                  on_round_end=lambda steps, a: rounds.append(steps))

    assert rounds == [128, 256]
    assert isinstance(agent, PPOAgent)


def test_same_seed_trains_the_same_agent():
    first = train(lambda: gym.make("CartPole-v1"), total_steps=128, config=TINY, seed=3)
    second = train(lambda: gym.make("CartPole-v1"), total_steps=128, config=TINY, seed=3)

    for a, b in zip(first.model.parameters(), second.model.parameters()):
        assert torch.equal(a, b)
