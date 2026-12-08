import pytest

torch = pytest.importorskip("torch")

from clickrl import grpo  # noqa: E402


def test_advantages_compare_within_the_group():
    result = grpo.advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]))
    assert torch.allclose(result, torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4)


def test_a_group_that_ties_has_no_signal():
    assert not grpo.has_signal(torch.ones(8))
    assert not grpo.has_signal(torch.zeros(8))
    assert grpo.has_signal(torch.tensor([0.0, 1.0]))


def test_gradient_raises_good_answers_and_lowers_bad_ones():
    logprobs = torch.full((2, 3), -1.0, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    grpo.policy_loss(logprobs, mask, torch.tensor([1.0, -1.0])).backward()
    # Gradient descent moves against the gradient.
    assert (logprobs.grad[0, :2] < 0).all()
    assert (logprobs.grad[1] > 0).all()
    assert logprobs.grad[0, 2] == 0  # padding
