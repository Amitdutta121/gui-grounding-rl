"""The GRPO objective.

Each prompt gets a group of sampled answers. An answer's advantage is how much better its reward is
than its own group's average, so no value model is needed. Training makes one update per batch of
samples, so the PPO probability ratio is exactly 1 and the objective reduces to a policy gradient.
"""

import torch


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Rewards of one group, normalized to zero mean and unit variance."""
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-6)


def has_signal(rewards: torch.Tensor) -> bool:
    """Whether a group has both better and worse answers. If all tie, there is nothing to learn."""
    return bool((rewards != rewards[0]).any())


def policy_loss(
    logprobs: torch.Tensor, mask: torch.Tensor, group_advantages: torch.Tensor
) -> torch.Tensor:
    """Summed loss over answers. `logprobs` and `mask` have shape (answers, tokens)."""
    mean_logprobs = (logprobs * mask).sum(1) / mask.sum(1)
    return -(group_advantages * mean_logprobs).sum()
