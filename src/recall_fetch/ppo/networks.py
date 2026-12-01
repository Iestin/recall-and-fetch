"""The dog's brain: an actor that picks actions and a critic that judges situations."""

import math

import torch
from torch import nn
from torch.distributions import Categorical

# Two layers of 64 units, the same size Stable-Baselines3 uses by default, so
# our PPO and SB3's can be compared fairly.
HIDDEN_SIZE = 64


def _layer(inputs: int, outputs: int, scale: float) -> nn.Linear:
    """Return a linear layer whose starting weights are set the way PPO expects.

    PyTorch's default starting weights work, but PPO implementations (SB3
    included) use "orthogonal" starting weights: random, but arranged so no
    two units start out doing the same thing. scale sets how big they start.
    Matching this matters for matching SB3's results.

    Args:
        inputs: How many numbers go in.
        outputs: How many numbers come out.
        scale: Size of the starting weights.

    Returns:
        The layer.
    """
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=scale)
    nn.init.zeros_(layer.bias)
    return layer


def _network(inputs: int, outputs: int, output_scale: float) -> nn.Sequential:
    """Return a network: two hidden layers of HIDDEN_SIZE with Tanh between."""
    return nn.Sequential(
        _layer(inputs, HIDDEN_SIZE, math.sqrt(2)),
        nn.Tanh(),
        _layer(HIDDEN_SIZE, HIDDEN_SIZE, math.sqrt(2)),
        nn.Tanh(),
        _layer(HIDDEN_SIZE, outputs, output_scale),
    )


class ActorCritic(nn.Module):
    """Two small networks that both read the same observation.

    The actor turns an observation into a probability for each action. The
    critic turns it into one number: how much reward it expects from here on.

    Attributes:
        actor: Observation in, one score (logit) per action out.
        critic: Observation in, one expected-reward number out.
    """

    def __init__(self, observation_size: int, action_count: int) -> None:
        """Build both networks.

        Args:
            observation_size: How many numbers an observation has (60 for
                plain Recall).
            action_count: How many actions the dog can choose from.
        """
        # nn.Module's own setup must run first: it's what lets PyTorch find
        # the networks below and their weights, to train them.
        super().__init__()

        # The actor's last layer starts with tiny weights (0.01), so every
        # action starts out about equally likely: the dog begins by exploring
        # rather than favoring whatever its random starting weights suggest.
        self.actor = _network(observation_size, action_count, output_scale=0.01)
        self.critic = _network(observation_size, 1, output_scale=1.0)

    def distribution(self, observation: torch.Tensor) -> Categorical:
        """Return the actor's probabilities over actions, for each observation.

        Args:
            observation: Shape (observation_size,) for one, or
                (batch, observation_size) for several at once.

        Returns:
            A Categorical distribution: .sample() picks actions,
            .log_prob(action) gives the log of an action's probability,
            .entropy() says how spread out the probabilities are.
        """
        # Categorical applies softmax itself: it turns the raw scores into
        # probabilities that add up to 1.
        return Categorical(logits=self.actor(observation))

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the critic's expected future reward for each observation.

        Args:
            observation: Shape (observation_size,) or (batch, observation_size).

        Returns:
            Shape () for one observation, or (batch,) for several.
        """
        # The critic outputs one number per observation in a list of length 1;
        # squeeze(-1) drops that extra layer of brackets.
        return self.critic(observation).squeeze(-1)
