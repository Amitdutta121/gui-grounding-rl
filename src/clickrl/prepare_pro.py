"""Prepare the ScreenSpot-Pro sample: 12 tasks from each of its 26 app sets.

    python -m clickrl.prepare_pro sample
    python -m clickrl.prepare_pro zoom --name sft_grpo

`sample` saves normal- and high-resolution versions. `zoom` builds the second pass of two-pass
zoom, by cropping the full screenshot around a model's normal-resolution click.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

from clickrl.clicks import Point, find_point
from clickrl.images import HIGH_PIXELS, NORMAL_PIXELS, shrink

REPO = "likaixin/ScreenSpot-Pro"
TASKS_PER_APP = 12
CROP_SIDE = 0.4  # crop width and height, as a share of the screen
RESOLUTIONS = {"pro_normal": NORMAL_PIXELS, "pro_high": HIGH_PIXELS}


def download(path: str) -> Path:
    return Path(hf_hub_download(REPO, path, repo_type="dataset"))


def sample_tasks() -> list[dict]:
    random.seed(0)
    annotations = sorted(
        f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".json")
    )
    tasks = []
    for name in annotations:
        app_tasks = json.loads(download(name).read_text(encoding="utf-8"))
        tasks += random.sample(app_tasks, TASKS_PER_APP)
    return tasks


def prepare_sample(output: Path) -> None:
    tasks = sample_tasks()
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(lambda task: download(f"images/{task['img_filename']}"), tasks))

    for split in ("pro_full", *RESOLUTIONS):
        (output / split).mkdir(parents=True, exist_ok=True)
    splits = {split: [] for split in RESOLUTIONS}
    for i, (task, path) in enumerate(zip(tasks, paths, strict=True)):
        image = Image.open(path).convert("RGB")
        image.save(output / f"pro_full/{i}.jpg", quality=95)
        x1, y1, x2, y2 = task["bbox"]
        for split, max_pixels in RESOLUTIONS.items():
            name = f"{split}/{i}.jpg"
            shrink(image, max_pixels).save(output / name, quality=93)
            splits[split].append(
                {
                    "image": name,
                    "instruction": task["instruction"],
                    "box": [
                        x1 / image.width,
                        y1 / image.height,
                        x2 / image.width,
                        y2 / image.height,
                    ],
                    "source": task["group"],
                    "type": task["ui_type"],
                }
            )
    for split, examples in splits.items():
        (output / f"{split}.json").write_text(json.dumps(examples), encoding="utf-8")
        print(f"{split}: {len(examples)} tasks")


def crop_origin(point: Point) -> Point:
    """Top-left corner of a crop centered on the point, kept inside the screen."""
    x, y = (min(max(v - CROP_SIDE / 2, 0), 1 - CROP_SIDE) for v in point)
    return x, y


def prepare_zoom(output: Path, results: Path, name: str) -> None:
    examples = json.loads((output / "pro_normal.json").read_text(encoding="utf-8"))
    lines = (results / "pro_normal" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    split = f"pro_zoom_{name}"
    (output / split).mkdir(parents=True, exist_ok=True)

    zoomed = []
    for i, (example, line) in enumerate(zip(examples, lines, strict=True)):
        x0, y0 = crop_origin(find_point(json.loads(line)["output"]) or (0.5, 0.5))
        image = Image.open(output / f"pro_full/{i}.jpg")
        corners = (x0, y0, x0 + CROP_SIDE, y0 + CROP_SIDE)
        sides = (image.width, image.height) * 2
        crop = image.crop(tuple(round(c * s) for c, s in zip(corners, sides, strict=True)))
        image_name = f"{split}/{i}.jpg"
        shrink(crop, NORMAL_PIXELS).save(output / image_name, quality=93)
        x1, y1, x2, y2 = example["box"]
        box = [
            (x1 - x0) / CROP_SIDE,
            (y1 - y0) / CROP_SIDE,
            (x2 - x0) / CROP_SIDE,
            (y2 - y0) / CROP_SIDE,
        ]
        zoomed.append({**example, "image": image_name, "box": box})
    (output / f"{split}.json").write_text(json.dumps(zoomed), encoding="utf-8")
    print(f"{split}: {len(zoomed)} tasks")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["sample", "zoom"])
    parser.add_argument("--name", help="model whose pro_normal results to zoom into")
    parser.add_argument("--output", type=Path, default=Path("data/clicks"))
    parser.add_argument("--results", type=Path, default=Path("results/clicks"))
    args = parser.parse_args()
    if args.command == "sample":
        prepare_sample(args.output)
    elif args.name:
        prepare_zoom(args.output, args.results, args.name)
    else:
        parser.error("zoom needs --name")


if __name__ == "__main__":
    main()
