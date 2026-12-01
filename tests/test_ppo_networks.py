import torch

from recall_fetch.ppo.networks import ActorCritic

OBSERVATION_SIZE = 60
ACTION_COUNT = 4


def test_distribution_has_one_probability_per_action():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    distribution = model.distribution(torch.rand(OBSERVATION_SIZE))

    assert distribution.probs.shape == (ACTION_COUNT,)
    assert torch.isclose(distribution.probs.sum(), torch.tensor(1.0))


def test_actions_start_about_equally_likely():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    probabilities = model.distribution(torch.rand(OBSERVATION_SIZE)).probs

    assert torch.allclose(probabilities, torch.full((ACTION_COUNT,), 1 / ACTION_COUNT), atol=0.02)


def test_sampled_action_is_valid():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    action = model.distribution(torch.rand(OBSERVATION_SIZE)).sample()

    assert 0 <= action.item() < ACTION_COUNT


def test_value_is_one_number_per_observation():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    assert model.value(torch.rand(OBSERVATION_SIZE)).shape == ()
    assert model.value(torch.rand(8, OBSERVATION_SIZE)).shape == (8,)


def test_batch_of_observations_gives_batch_of_distributions():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    distribution = model.distribution(torch.rand(8, OBSERVATION_SIZE))

    assert distribution.sample().shape == (8,)
    assert distribution.entropy().shape == (8,)


def test_actor_and_critic_have_separate_weights():
    model = ActorCritic(OBSERVATION_SIZE, ACTION_COUNT)

    actor_ids = {id(p) for p in model.actor.parameters()}
    critic_ids = {id(p) for p in model.critic.parameters()}

    assert actor_ids.isdisjoint(critic_ids)
    assert len(list(model.parameters())) == 12
