"""Scoring rules for the seven general vision benchmarks."""

import re
from typing import Any

SHORT_ANSWER = 40  # characters; longer answers are treated as reasoning followed by a conclusion


def is_correct(benchmark: str, output: str, answer: Any, category: str) -> bool:
    match benchmark:
        case "MMStar" | "CV-Bench":
            return choice_letter(output) == answer
        case "RealWorldQA":  # mixes multiple-choice and short-answer questions
            if re.fullmatch("[A-F]", answer):
                return choice_letter(output) == answer
            return normalize(output) == normalize(answer)
        case "ChartQA":
            return chart_match(output, answer) or chart_match_without_units(output, answer)
        case "OCRBench":
            return contains_text(output, answer, math="Mathematical" in category)
        case "CountBenchQA":
            number = re.search(r"\d+", output)
            return number is not None and number[0] == answer
        case "HallusionBench":
            return yes_or_no(output) == answer
    raise ValueError(f"Unknown benchmark: {benchmark}")


def choice_letter(output: str) -> str | None:
    """The multiple-choice letter the output settles on."""
    output = output.strip()
    if len(output) <= SHORT_ANSWER or re.match(r"^\(?[A-F]\)?\s*(?:\n|[.:)]\s)", output):
        match = re.match(r"^\W*([A-F])(?![A-Za-z])", output)
        if match:
            return match[1]

    text = output.replace("*", "")
    last_line = re.search(r"(?:^|\n)\W*([A-F])(?:\W[^\n]{0,60})?$", text)
    if last_line:
        return last_line[1]
    stated = re.findall(
        r"(?i:answer|option|choice)(?i:\s+(?:is|would be|likely|format))*\W*([A-F])(?![A-Za-z])",
        text,
    )
    letters = stated or re.findall(r"\(([A-F])\)", text)
    return letters[-1] if letters else None


def yes_or_no(output: str) -> str | None:
    text = output.lower().replace("yes or no", "")
    found = re.findall(r"\b(yes|no)\b", text)
    if not found:
        return None
    answers_first = len(output) <= SHORT_ANSWER or re.match(r"\W*(yes|no)\b", text)
    return found[0] if answers_first else found[-1]


def contains_text(output: str, answers: list[str], math: bool) -> bool:
    """OCRBench's official rule: the output contains an accepted answer."""

    def clean(text: str) -> str:
        text = text.strip().replace("\n", " ")
        return text.replace(" ", "") if math else text.lower()

    return any(clean(answer) in clean(output) for answer in answers)


def normalize(text: str) -> str:
    return re.sub(r"[^\w\s.%-]", "", text.lower()).strip().rstrip(".")


def number_readings(text: str) -> set[float]:
    """The values a number can stand for. "5%" may mean 5 or 0.05."""
    text = text.strip().rstrip(".").replace(",", "").replace("$", "")
    try:
        value = float(text.rstrip("%"))
    except ValueError:
        return set()
    return {value, value / 100} if text.endswith("%") else {value}


def within_5_percent(value: float, target: float) -> bool:
    return abs(value - target) <= 0.05 * abs(target)


def chart_match(output: str, answers: list[str]) -> bool:
    """ChartQA's relaxed accuracy: numbers within 5%, anything else an exact match."""
    values = number_readings(output)
    for answer in answers:
        targets = number_readings(answer)
        if values and targets:
            if any(within_5_percent(v, t) for v in values for t in targets):
                return True
        elif normalize(output) == normalize(answer):
            return True
    return False


UNITS = re.compile(
    r"\b(million|billion|trillion|thousand|percent|percentage points?|u\.?s\.?|us|dollars?|euros?"
    r"|pounds?|people|years?|usd|of|metric|tons?|tonnes?|yen|yuan|gbp|cents?|units?|points?|per"
    r"|inhabitants|users|cases|deaths|in)\b\.?|[$€£]",
    re.IGNORECASE,
)


def strip_units(text: str) -> str:
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", UNITS.sub("", text))  # also joins "12 000"
    return text.strip(" .")


def chart_match_without_units(output: str, answers: list[str]) -> bool:
    """Accepts "34.07 million" where the key says "34.07"."""
    stripped = strip_units(output)
    return bool(stripped) and chart_match(stripped, [strip_units(a) for a in answers])
