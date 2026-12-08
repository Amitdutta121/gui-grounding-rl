"""The click task: prompt, answer parsing, and reward.

Model coordinates run from 0 to 1000. Points and boxes in this package run from 0 to 1.
"""

import json
import re
from collections.abc import Sequence

Point = tuple[float, float]

PROMPT = (
    'Locate "{instruction}" in this screenshot. Output only the click point as JSON: '
    '{{"point_2d": [x, y]}}, with coordinates from 0 to 1000.'
)


def format_prompt(instruction: str) -> str:
    return PROMPT.format(instruction=instruction)


def format_answer(box: Sequence[float]) -> str:
    """The supervised target: the center of the box."""
    x = round(500 * (box[0] + box[2]))
    y = round(500 * (box[1] + box[3]))
    return f'{{"point_2d": [{x}, {y}]}}'


def _single_key_object(pairs: list) -> dict | None:
    # Rejecting extra and repeated keys stops the model from hedging with several points.
    return dict(pairs) if len(pairs) == 1 else None


def parse_point(text: str) -> Point | None:
    """The point in a well-formed answer, or None. This is what the reward accepts."""
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", text).strip()
    try:
        x, y = json.loads(text, object_pairs_hook=_single_key_object)["point_2d"]
        return float(x) / 1000, float(y) / 1000
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def find_point(text: str) -> Point | None:
    """The first two numbers in the answer, even if it is not valid JSON.

    Benchmarks use this so that an untrained model is not marked wrong for formatting alone.
    """
    numbers = re.findall(r"-?\d+\.?\d*", text.replace("_2d", ""))
    if len(numbers) < 2:
        return None
    return float(numbers[0]) / 1000, float(numbers[1]) / 1000


def is_hit(point: Point | None, box: Sequence[float]) -> bool:
    if point is None:
        return False
    x, y = point
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def reward(text: str, box: Sequence[float]) -> float:
    """1 for a well-formed answer that lands inside the box, otherwise 0.

    An earlier version used `find_point` here. GRPO then drifted into malformed answers such as
    `{"point_2d": ["179, 412]`, which earned full reward but broke every JSON parser.
    """
    return float(is_hit(parse_point(text), box))
