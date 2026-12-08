"""Measure click accuracy.

python -m clickrl.eval_clicks --name sft_grpo --model models/sft_grpo.gguf --split screenspot_v2
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from clickrl.clicks import find_point, format_prompt, is_hit, parse_point
from clickrl.server import Question, ask_all, llama_server

CONTEXT_PER_SLOT = 6144
MAX_TOKENS = 96


def read_questions(examples: list[dict], data: Path) -> Iterator[Question]:
    for i, example in enumerate(examples):
        image = (data / example["image"]).read_bytes()
        yield Question(i, image, "image/jpeg", format_prompt(example["instruction"]))


def grade(example: dict, output: str) -> dict:
    return {
        "image": example["image"],
        "type": example.get("type"),
        "source": example["source"],
        "output": output,
        "hit": is_hit(find_point(output), example["box"]),
        "valid": parse_point(output) is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="name for the results file")
    parser.add_argument("--model", type=Path, required=True, help="language model (GGUF)")
    parser.add_argument("--mmproj", type=Path, default=Path("models/qwen-mmproj.gguf"))
    parser.add_argument("--split", required=True, help="dev, screenspot_v2, pro_normal, ...")
    parser.add_argument("--data", type=Path, default=Path("data/clicks"))
    parser.add_argument("--results", type=Path, default=Path("results/clicks"))
    args = parser.parse_args()

    examples = json.loads((args.data / f"{args.split}.json").read_text(encoding="utf-8"))
    outputs: dict[int, str] = {}
    with llama_server(args.model, args.mmproj, CONTEXT_PER_SLOT):
        failures = ask_all(
            read_questions(examples, args.data),
            MAX_TOKENS,
            lambda i, text, _: outputs.update({i: text}),
        )

    rows = [grade(example, outputs.get(i, "")) for i, example in enumerate(examples)]
    path = args.results / args.split / f"{args.name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    accuracy = sum(row["hit"] for row in rows) / len(rows)
    print(f"{args.name} on {args.split}: {accuracy:.1%} of {len(rows)} ({failures} failed)")


if __name__ == "__main__":
    main()
