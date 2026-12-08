"""Run the seven general vision benchmarks. An interrupted run resumes where it stopped.

python -m clickrl.eval_vision --name sft_grpo --model models/sft_grpo.gguf
"""

import argparse
import csv
import json
from collections.abc import Iterator
from pathlib import Path

from clickrl.server import Question, ask_all, llama_server
from clickrl.vision_scoring import is_correct
from clickrl.vision_tasks import BENCHMARKS, encode_image, load_tasks

CONTEXT_PER_SLOT = 20480
MAX_TOKENS = 2048


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def run(benchmarks: list[str], output_path: Path) -> int:
    """Answer the remaining questions, appending to output_path. Returns the number that failed."""
    done = {(row["benchmark"], row["index"]) for row in read_jsonl(output_path)}

    def remaining() -> Iterator[Question]:
        for benchmark in benchmarks:
            for task in load_tasks(benchmark):
                if (benchmark, task.index) not in done:
                    yield Question(task, *encode_image(task.image), task.prompt)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as file:

        def save(task, text: str, finish_reason: str) -> None:
            row = {
                "benchmark": task.benchmark,
                "index": task.index,
                "category": task.category,
                "answer": task.answer,
                "output": text,
                "finish_reason": finish_reason,
            }
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()

        return ask_all(remaining(), MAX_TOKENS, save)


def write_scores(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (BENCHMARKS.index(row["benchmark"]), row["index"]))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["benchmark", "index", "correct"])
        for row in rows:
            correct = is_correct(row["benchmark"], row["output"], row["answer"], row["category"])
            writer.writerow([row["benchmark"], row["index"], int(correct)])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", required=True, help="name for the results file")
    parser.add_argument("--model", type=Path, required=True, help="language model (GGUF)")
    parser.add_argument("--mmproj", type=Path, default=Path("models/qwen-mmproj.gguf"))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--outputs", type=Path, default=Path("outputs/vision"))
    parser.add_argument("--results", type=Path, default=Path("results/vision"))
    args = parser.parse_args()

    output_path = args.outputs / f"{args.name}.jsonl"
    with llama_server(args.model, args.mmproj, CONTEXT_PER_SLOT):
        failures = run(args.benchmarks, output_path)
    write_scores(read_jsonl(output_path), args.results / f"{args.name}.csv")
    print(f"{args.name}: {failures} questions failed. See `python -m clickrl.report`.")


if __name__ == "__main__":
    main()
