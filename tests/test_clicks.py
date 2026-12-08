import pytest

from clickrl.clicks import find_point, format_answer, format_prompt, is_hit, parse_point, reward

BOX = [0.1, 0.2, 0.3, 0.4]


def test_prompt_contains_literal_json():
    assert '"open menu"' in format_prompt("open menu")
    assert '{"point_2d": [x, y]}' in format_prompt("open menu")


def test_supervised_target_earns_full_reward():
    assert format_answer(BOX) == '{"point_2d": [200, 300]}'
    assert reward(format_answer(BOX), BOX) == 1


def test_code_fences_are_allowed():
    assert parse_point('```json\n{"point_2d": [200, 300]}\n```') == (0.2, 0.3)


def test_click_outside_the_box_earns_nothing():
    assert reward('{"point_2d": [500, 300]}', BOX) == 0


@pytest.mark.parametrize(
    "text",
    [
        '{"point_2d": ["200, 300]',  # the reward hack GRPO found
        "200, 300",
        '{"point_2d": [200, 300], "other": [1, 2]}',
        '{"point_2d": [900, 900], "point_2d": [200, 300]}',
        '{"point_2d": [200, 300, 400]}',
        '{"point": [200, 300]}',
        "[200, 300]",
        "",
    ],
)
def test_malformed_answers_earn_nothing(text):
    assert reward(text, BOX) == 0


def test_benchmark_parsing_is_lenient():
    assert find_point('{"point_2d": ["200, 300]') == (0.2, 0.3)
    assert find_point("no idea") is None


def test_hit_includes_the_border():
    assert is_hit((0.1, 0.2), BOX)
    assert not is_hit((0.09, 0.2), BOX)
    assert not is_hit(None, BOX)
