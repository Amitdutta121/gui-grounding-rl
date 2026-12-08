import pytest

from clickrl.vision_scoring import choice_letter, is_correct, yes_or_no


@pytest.mark.parametrize(
    ("output", "letter"),
    [
        ("B", "B"),
        ("(C) the red one", "C"),
        ("The chair is closer to the camera, so the answer is **D**.", "D"),
        ("Step 1: compare A and B.\nStep 2: A is larger than it looks.\nB", "B"),
        ("I cannot tell", None),
    ],
)
def test_choice_letter(output, letter):
    assert choice_letter(output) == letter


def test_yes_or_no():
    assert yes_or_no("Yes.") == "yes"
    assert yes_or_no("No, the left line is longer, which might surprise you: yes") == "no"
    assert yes_or_no("Looking at both lines in the picture carefully, I would say no") == "no"


@pytest.mark.parametrize(
    ("output", "answer"),
    [
        ("34.07 million", "34.07"),
        ("€20", "20"),
        ("5%", "0.05"),
        ("5%", "5"),
        ("104", "100"),
        ("Blue.", "blue"),
    ],
)
def test_chart_accepts(output, answer):
    assert is_correct("ChartQA", output, [answer], "")


# Regression test: a garbled currency pattern once deleted the digits 0, 2, and 3.
@pytest.mark.parametrize(("output", "answer"), [("12", "13"), ("2.4", "3.4"), ("120", "130")])
def test_chart_rejects(output, answer):
    assert not is_correct("ChartQA", output, [answer], "")


def test_ocr_ignores_spaces_only_in_math():
    category = "Handwritten Mathematical Expression Recognition"
    assert is_correct("OCRBench", "x ^ 2", ["x^2"], category)
    assert not is_correct("OCRBench", "new york", ["newyork"], "Scene Text Recognition")


def test_counting_uses_the_first_number():
    assert is_correct("CountBenchQA", "There are 4.", "4", "")
    assert not is_correct("CountBenchQA", "many", "4", "")
