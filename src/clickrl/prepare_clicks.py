"""Download ScreenSpot-v2 (test) and WaveUI (training), and remove test items from training.

python -m clickrl.prepare_clicks
"""

import argparse
import io
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from clickrl.images import NORMAL_PIXELS, difference_hash, hash_distances, shrink

TEST_REPO = "HongxinLi/ScreenSpot_v2"
TEST_SHARDS = [f"data/test-{i:05d}-of-00002.parquet" for i in range(2)]
TRAIN_REPO = "agentsea/wave-ui-25k"
TRAIN_SHARDS = [f"data/train-{i:05d}-of-00022.parquet" for i in range(9)]

# WaveUI also includes ScreenSpot itself, which is the test set.
TRAIN_SOURCES = {"webui", "roboflow", "omniact", "motif"}
NEAR_DUPLICATE_BITS = 12
MAX_BOX_AREA = 0.1
MIN_BOX_SIDE_PIXELS = 6
DEV_SIZE = 400


def read_shard(repo: str, shard: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, shard, repo_type="dataset"))


def open_image(row: pd.Series) -> Image.Image:
    return Image.open(io.BytesIO(row["image"]["bytes"]))


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shrink(image, NORMAL_PIXELS).save(path, quality=93)


def save_split(examples: list[dict], path: Path) -> None:
    path.write_text(json.dumps(examples), encoding="utf-8")
    print(f"{path}: {len(examples)} examples")


def prepare_test(output: Path) -> np.ndarray:
    """Save ScreenSpot-v2 and return the hashes of its screenshots."""
    table = pd.concat([read_shard(TEST_REPO, s) for s in TEST_SHARDS], ignore_index=True)
    hashes, examples = {}, []
    for _, row in table.iterrows():
        name = f"screenspot_v2/{Path(row['file_name']).stem}.jpg"
        if name not in hashes:
            image = open_image(row)
            hashes[name] = difference_hash(image)
            save_image(image, output / name)
        examples.append(
            {
                "image": name,
                "instruction": row["instruction"],
                "box": [float(v) for v in row["bbox"]],
                "source": row["data_source"],
                "type": row["data_type"],
            }
        )
    save_split(examples, output / "screenspot_v2.json")
    return np.stack(list(hashes.values()))


def relative_box(row: pd.Series, image: Image.Image) -> list[float]:
    x1, y1, x2, y2 = row["bbox"]
    return [x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height]


def reject_reason(row: pd.Series, box: list[float], image: Image.Image) -> str | None:
    x1, y1, x2, y2 = box
    # Some boxes overshoot the image by a rounding error.
    if not (0 <= x1 < x2 <= 1.001 and 0 <= y1 < y2 <= 1.001):
        return "invalid box"
    if (x2 - x1) * (y2 - y1) > MAX_BOX_AREA:
        return "box too large"
    if min((x2 - x1) * image.width, (y2 - y1) * image.height) < MIN_BOX_SIDE_PIXELS:
        return "box too small"
    return None


def choose_instruction(row: pd.Series) -> str:
    """Usually the element's name ("email link"), sometimes its purpose ("open the blog")."""
    purpose = row["purpose"]
    use_purpose = random.random() < 0.35
    if use_purpose and isinstance(purpose, str) and len(purpose) > 8:
        return purpose.removeprefix("to ").strip()
    return row["name"].strip()


def prepare_train(output: Path, test_hashes: np.ndarray) -> None:
    examples, rejected, images = [], Counter(), {}
    for shard in TRAIN_SHARDS:
        for _, row in read_shard(TRAIN_REPO, shard).iterrows():
            if row["source"] not in TRAIN_SOURCES:
                rejected[f"source {row['source']}"] += 1
                continue
            if row["language"] != "English" or not row["name"] or row["name"] == "null":
                rejected["not English, or unnamed"] += 1
                continue
            image = open_image(row)
            box = relative_box(row, image)
            if reason := reject_reason(row, box, image):
                rejected[reason] += 1
                continue
            image_hash = difference_hash(image)
            if hash_distances(test_hashes, image_hash).min() <= NEAR_DUPLICATE_BITS:
                rejected["near-duplicate of a test screenshot"] += 1
                continue

            key = image_hash.tobytes()
            if key not in images:
                images[key] = f"train/{len(images)}.jpg"
                save_image(image, output / images[key])
            examples.append(
                {
                    "image": images[key],
                    "instruction": choose_instruction(row),
                    "box": box,
                    "source": row["source"],
                }
            )

    # Split by screenshot, so that dev screenshots are never seen in training.
    names = sorted(images.values())
    random.shuffle(names)
    dev_images = set(names[:DEV_SIZE])
    dev = [e for e in examples if e["image"] in dev_images][:DEV_SIZE]
    train = [e for e in examples if e["image"] not in dev_images]
    random.shuffle(train)
    save_split(train, output / "train.json")
    save_split(dev, output / "dev.json")
    for reason, count in rejected.most_common():
        print(f"  rejected {count}: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=Path("data/clicks"))
    args = parser.parse_args()
    random.seed(0)
    test_hashes = prepare_test(args.output)
    prepare_train(args.output, test_hashes)


if __name__ == "__main__":
    main()
