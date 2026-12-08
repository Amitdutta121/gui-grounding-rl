import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from clickrl.model import answer_mask  # noqa: E402


def test_mask_keeps_tokens_through_the_first_eos():
    eos = 9
    answers = torch.tensor([[1, 9, 0, 0], [1, 2, 3, 4], [9, 9, 1, 9]])
    expected = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]]).float()
    assert torch.equal(answer_mask(answers, eos), expected)
