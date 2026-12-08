"""Print the result tables in the README, computed from results/.

python -m clickrl.report
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clickrl.stats import bootstrap_means, interval
from clickrl.vision_tasks import BENCHMARKS

START, CONTROL, BEST = "blend", "sft_sft", "sft_grpo"
CLICK_MODELS = ["blend", "grpo_v1", "grpo", "sft", "sft_sft", "sft_grpo"]
VISION_BASES = ["qwen", "visionpsy", "blend"]
VISION_TRAINED = ["sft", "grpo", "sft_grpo"]


def read_clicks(results: Path, split: str, model: str) -> pd.DataFrame:
    # Zoomed screenshots depend on the model's own first click, so each model has its own split.
    folder = f"pro_zoom_{model}" if split == "pro_zoom" else split
    path = results / "clicks" / folder / f"{model}.jsonl"
    with path.open(encoding="utf-8") as file:
        return pd.DataFrame(json.loads(line) for line in file)


def read_vision(results: Path, model: str) -> pd.Series:
    table = pd.read_csv(results / "vision" / f"{model}.csv")
    return table.set_index(["benchmark", "index"])["correct"]


def format_change(change: float, means: np.ndarray) -> str:
    low, high = interval(means)
    return f"{100 * change:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def click_change(new: pd.DataFrame, old: pd.DataFrame, images: pd.Series) -> str:
    change = new["hit"].astype(int) - old["hit"].astype(int)
    return format_change(change.mean(), bootstrap_means(change, groups=images))


def percent(values: pd.Series) -> str:
    return f"{100 * values.mean():.1f}"


def print_table(header: list[str], rows: list[list[str]]) -> None:
    for row in [header, ["---"] * len(header), *rows]:
        print("| " + " | ".join(row) + " |")
    print()


def report_screenspot_v2(results: Path) -> None:
    clicks = {m: read_clicks(results, "screenspot_v2", m) for m in CLICK_MODELS}
    start = clicks[START]
    print(f"## ScreenSpot-v2 ({len(start)} tasks)\n")
    rows = []
    for model, table in clicks.items():
        by_type = [percent(table.loc[table["type"] == t, "hit"]) for t in ("text", "icon")]
        gain = "" if model == START else click_change(table, start, start["image"])
        rows.append([model, percent(table["hit"]), gain, *by_type, percent(table["valid"])])
    print_table(["model", "accuracy", "gain (95% CI)", "text", "icon", "valid JSON"], rows)
    gain = click_change(clicks[BEST], clicks[CONTROL], start["image"])
    print(f"{BEST} vs. {CONTROL}: {gain}\n")


def report_screenspot_pro(results: Path) -> None:
    models = [START, CONTROL, BEST]
    print("## ScreenSpot-Pro sample\n")
    rows = []
    for split in ("pro_normal", "pro_zoom", "pro_high"):
        clicks = {m: read_clicks(results, split, m) for m in models}
        # Each task is its own group: image names differ by split and model, tasks do not.
        tasks = pd.Series(clicks[START].index)
        rows.append(
            [
                split,
                *(percent(t["hit"]) for t in clicks.values()),
                click_change(clicks[BEST], clicks[START], tasks),
                click_change(clicks[BEST], clicks[CONTROL], tasks),
            ]
        )
        if split == "pro_high":
            for kind in ("text", "icon"):
                scores = [percent(t.loc[t["type"] == kind, "hit"]) for t in clicks.values()]
                rows.append([f"{split}, {kind} only", *scores, "", ""])
    print_table(["split", *models, f"{BEST} vs. {START}", f"{BEST} vs. {CONTROL}"], rows)


def report_vision_bases(results: Path) -> None:
    scores = {m: read_vision(results, m) for m in VISION_BASES}
    print("## General vision benchmarks: building the starting model\n")
    rows = [
        [b, f"{len(scores[START][b]):,}", *(percent(s[b]) for s in scores.values())]
        for b in BENCHMARKS
    ]
    means = [f"{100 * np.mean([s[b].mean() for b in BENCHMARKS]):.1f}" for s in scores.values()]
    print_table(["benchmark", "questions", *VISION_BASES], [*rows, ["mean", "", *means]])


def report_vision_trained(results: Path) -> None:
    start = read_vision(results, START)
    trained = {m: read_vision(results, m) for m in VISION_TRAINED}
    print(f"## General vision benchmarks: change from {START} (95% CI)\n")
    columns = []
    for scores in trained.values():
        change = (scores - start).dropna()  # skips the few questions that timed out
        means = [bootstrap_means(change[b], seed=i) for i, b in enumerate(BENCHMARKS)]
        column = [
            format_change(change[b].mean(), m) for b, m in zip(BENCHMARKS, means, strict=True)
        ]
        overall = np.mean([change[b].mean() for b in BENCHMARKS])
        columns.append([*column, format_change(overall, np.mean(means, axis=0))])
    rows = [list(row) for row in zip([*BENCHMARKS, "mean"], *columns, strict=True)]
    print_table(["benchmark", *VISION_TRAINED], rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    report_screenspot_v2(args.results)
    report_screenspot_pro(args.results)
    report_vision_bases(args.results)
    report_vision_trained(args.results)


if __name__ == "__main__":
    main()
