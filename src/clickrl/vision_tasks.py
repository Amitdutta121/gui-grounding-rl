"""The seven general vision benchmarks, used to check that click training does not hurt."""

import io
from collections.abc import Iterator
from typing import Any, NamedTuple

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

FILES = {
    "MMStar": ("Lin-Chen/MMStar", ["mmstar.parquet"]),
    "RealWorldQA": (
        "xai-org/RealworldQA",
        ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"],
    ),
    "ChartQA": ("HuggingFaceM4/ChartQA", ["data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"]),
    "OCRBench": ("echo840/OCRBench", ["data/test-00000-of-00001.parquet"]),
    "CountBenchQA": ("vikhyatk/CountBenchQA", ["data/test-00000-of-00001.parquet"]),
    "CV-Bench": ("nyu-visionx/CV-Bench", ["test_2d.parquet", "test_3d.parquet"]),
    "HallusionBench": (
        "lmms-lab-encoder/HallusionBench",
        ["data/image-00000-of-00001.parquet"],
    ),
}
BENCHMARKS = list(FILES)

LETTER = "\nAnswer with the option's letter from the given choices directly."
SHORT = "\nAnswer the question using a single word or phrase."
NUMBER = "\nAnswer with a single number."
YES_NO = "\nAnswer yes or no."


class Task(NamedTuple):
    benchmark: str
    index: int
    image: bytes
    prompt: str
    answer: Any  # a list for benchmarks with several accepted answers
    category: str


def load_table(benchmark: str) -> pd.DataFrame:
    repo, files = FILES[benchmark]
    paths = [hf_hub_download(repo, file, repo_type="dataset") for file in files]
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def _fields(benchmark: str, row: pd.Series) -> tuple[str, Any, str]:
    """Prompt, answer, and category of one row."""
    match benchmark:
        case "MMStar":
            return row["question"] + LETTER, row["answer"], row["category"]
        case "RealWorldQA":
            return row["question"], row["answer"], ""
        case "ChartQA":
            return row["query"] + SHORT, list(row["label"]), str(row["human_or_machine"])
        case "OCRBench":
            return row["question"], list(row["answer"]), row["question_type"]
        case "CountBenchQA":
            return row["question"] + NUMBER, str(row["number"]), ""
        case "CV-Bench":
            return row["prompt"] + LETTER, row["answer"].strip("()"), row["task"]
        case "HallusionBench":
            answer = "yes" if row["gt_answer"] == "1" else "no"
            return row["question"] + YES_NO, answer, row["subcategory"]
    raise ValueError(f"Unknown benchmark: {benchmark}")


def load_tasks(benchmark: str) -> Iterator[Task]:
    for index, row in load_table(benchmark).iterrows():
        image = row["image"] if benchmark == "MMStar" else row["image"]["bytes"]
        yield Task(benchmark, int(index), image, *_fields(benchmark, row))


def encode_image(data: bytes) -> tuple[bytes, str]:
    """Image bytes and MIME type, converted to PNG unless already an RGB JPEG or PNG."""
    image = Image.open(io.BytesIO(data))
    if image.format in ("JPEG", "PNG") and image.mode == "RGB":
        return data, f"image/{image.format.lower()}"
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return buffer.getvalue(), "image/png"
