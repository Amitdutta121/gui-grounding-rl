"""Render the README's demo video and example images from saved clicks. Needs ffmpeg.

python -m clickrl.prepare_pro sample
python -m clickrl.demo
"""

import argparse
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from clickrl.clicks import Point, find_point, is_hit

# Index in the ScreenSpot-Pro sample, file name, and the app to show in the header.
EXAMPLES = [
    (30, "blender", "Blender"),
    (278, "vscode", "VS Code"),
    (126, "zoom", "Zoom"),
    (307, "word", "Word"),
    (170, "powerpoint", "PowerPoint"),
    (69, "excel", "Excel"),
    (31, "blender_miss", "Blender"),
]
BEFORE, AFTER = "blend", "sft_grpo"

FPS = 30
WIDTH, HEADER, VIEW_HEIGHT = 1280, 80, 640
HEIGHT = HEADER + VIEW_HEIGHT
MIN_ZOOM_WIDTH = 0.3  # narrowest zoom, as a share of the screen

BACKGROUND = "#14161a"
WHITE, GRAY, GREEN, RED = "#f5f5f5", "#9aa0a8", "#4ade80", "#ff6b6b"

Rect = tuple[float, float, float, float]


@dataclass
class Example:
    name: str
    app: str
    instruction: str
    screen: Image.Image  # padded to the shape of the view
    box: Rect  # this and the points below are in screen pixels
    before: Point
    after: Point

    @property
    def hits(self) -> dict[str, bool]:
        return {
            "Before": is_hit(self.before, self.box),
            "After": is_hit(self.after, self.box),
        }

    @property
    def zoom(self) -> Rect:
        """The part of the screen that shows the target and both clicks."""
        xs = [self.box[0], self.box[2], self.before[0], self.after[0]]
        ys = [self.box[1], self.box[3], self.before[1], self.after[1]]
        aspect = WIDTH / VIEW_HEIGHT
        width = max(
            1.4 * (max(xs) - min(xs)),
            1.7 * (max(ys) - min(ys)) * aspect,
            MIN_ZOOM_WIDTH * self.screen.width,
        )
        width = min(width, self.screen.width)
        height = width / aspect
        left = min(max((min(xs) + max(xs) - width) / 2, 0), self.screen.width - width)
        top = min(max((min(ys) + max(ys) - height) / 2, 0), self.screen.height - height)
        return left, top, left + width, top + height


def load_example(data: Path, results: Path, index: int, name: str, app: str) -> Example:
    task = json.loads((data / "pro_high.json").read_text(encoding="utf-8"))[index]
    image = Image.open(data / f"pro_full/{index}.jpg").convert("RGB")

    width = max(image.width, round(image.height * WIDTH / VIEW_HEIGHT))
    height = round(width * VIEW_HEIGHT / WIDTH)
    left, top = (width - image.width) // 2, (height - image.height) // 2
    screen = Image.new("RGB", (width, height), BACKGROUND)
    screen.paste(image, (left, top))

    def to_pixels(point: Point) -> Point:
        return left + point[0] * image.width, top + point[1] * image.height

    def click(model: str) -> Point:
        lines = (results / f"pro_high/{model}.jsonl").read_text(encoding="utf-8").splitlines()
        return to_pixels(find_point(json.loads(lines[index])["output"]))

    instruction = task["instruction"].strip().rstrip(".")
    return Example(
        name=name,
        app=app,
        instruction=instruction[0].upper() + instruction[1:],
        screen=screen,
        box=(*to_pixels(task["box"][:2]), *to_pixels(task["box"][2:])),
        before=click(BEFORE),
        after=click(AFTER),
    )


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def mix(a: tuple[float, ...], b: tuple[float, ...], t: float) -> tuple[float, ...]:
    return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))


def to_view(point: Point, rect: Rect) -> Point:
    scale = WIDTH / (rect[2] - rect[0])
    return (point[0] - rect[0]) * scale, HEADER + (point[1] - rect[1]) * scale


def draw_label(
    draw: ImageDraw.ImageDraw, point: Point, text: str, color: str, on_right: bool
) -> None:
    x, y = point
    width = draw.textlength(text, font=font(24)) + 20
    left = min(max(x if on_right else x - width, 8), WIDTH - width - 8)
    draw.rounded_rectangle((left, y - 18, left + width, y + 18), 6, fill=BACKGROUND)
    draw.text((left + width / 2, y), text, color, font(24), anchor="mm")


def draw_marker(draw: ImageDraw.ImageDraw, point: Point, hit: bool) -> None:
    x, y = point
    if hit:
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=GREEN, outline=BACKGROUND, width=3)
        return
    for stroke, color in ((10, BACKGROUND), (5, RED)):
        draw.line((x - 11, y - 11, x + 11, y + 11), color, stroke)
        draw.line((x - 11, y + 11, x + 11, y - 11), color, stroke)


def draw_clicks(
    draw: ImageDraw.ImageDraw, example: Example, rect: Rect, clicks: tuple[str, ...]
) -> None:
    x1, y1 = to_view(example.box[:2], rect)
    x2, y2 = to_view(example.box[2:], rect)
    points = {"Before": example.before, "After": example.after}
    # Each label goes on the side facing away from the others, so that none covers the target.
    missed_right = example.before[0] > (example.box[0] + example.box[2]) / 2
    beside_target = (x1 - 12 if missed_right else x2 + 12, (y1 + y2) / 2)

    if "After" in clicks:
        hit = example.hits["After"]
        color = GREEN if hit else WHITE
        draw.rectangle((x1 - 4, y1 - 4, x2 + 4, y2 + 4), outline=color, width=3)
        draw_label(draw, beside_target, "After" if hit else "Target", color, not missed_right)
    for name in clicks:
        x, y = to_view(points[name], rect)
        hit = example.hits[name]
        draw_marker(draw, (x, y), hit)
        if not hit:
            draw_label(draw, (x + (20 if missed_right else -20), y), name, RED, missed_right)


def draw_cursor(draw: ImageDraw.ImageDraw, point: Point) -> None:
    shape = [(0, 0), (0, 34), (8, 27), (14, 40), (20, 37), (14, 25), (25, 25)]
    outline = [(point[0] + x, point[1] + y) for x, y in shape]
    draw.polygon(outline, fill="white", outline="black", width=2)


def draw_frame(
    example: Example,
    rect: Rect,
    clicks: tuple[str, ...] = (),
    cursor: Point | None = None,
    background: Image.Image | None = None,
) -> Image.Image:
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    view = background or draw_view(example, rect)
    frame.paste(view, (0, HEADER))
    draw = ImageDraw.Draw(frame)

    draw_clicks(draw, example, rect, clicks)
    if cursor:
        draw_cursor(draw, to_view(cursor, rect))

    draw.rectangle((0, 0, WIDTH, HEADER), fill=BACKGROUND)
    draw.text((28, HEADER / 2), f"“{example.instruction}”", WHITE, font(32), anchor="lm")
    draw.text((WIDTH - 28, HEADER / 2), example.app, GRAY, font(26), anchor="rm")
    return frame


def draw_view(example: Example, rect: Rect) -> Image.Image:
    size = (WIDTH, VIEW_HEIGHT)
    return example.screen.resize(size, Image.Resampling.LANCZOS, box=rect)


def steps(seconds: float) -> Iterator[float]:
    count = round(seconds * FPS)
    for i in range(count):
        yield ease((i + 1) / count)


def animate(example: Example) -> Iterator[Image.Image]:
    """Show the whole screen, zoom in, then click as the model did before and after training."""
    full = (0, 0, example.screen.width, example.screen.height)
    zoom = example.zoom
    start = ((zoom[0] + zoom[2]) / 2, zoom[1] + 0.9 * (zoom[3] - zoom[1]))

    opening = draw_frame(example, full)
    for _ in steps(1.0):
        yield opening
    for t in steps(0.8):
        yield draw_frame(example, mix(full, zoom, t))

    view = draw_view(example, zoom)
    moves = [
        ((), start, example.before, ("Before",), 1.0),
        (("Before",), example.before, example.after, ("Before", "After"), 1.6),
    ]
    for shown, origin, target, clicked, pause in moves:
        for t in steps(0.7):
            yield draw_frame(example, zoom, shown, mix(origin, target, t), view)
        still = draw_frame(example, zoom, clicked, background=view)
        for _ in steps(pause):
            yield still


def draw_still(example: Example) -> Image.Image:
    return draw_frame(example, example.zoom, ("Before", "After"))


def write_video(frames: Iterator[Image.Image], path: Path) -> None:
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264"]
    command += ["-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    with subprocess.Popen([*command, str(path)], stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(frame.tobytes())
    if process.returncode:
        raise RuntimeError("ffmpeg failed")


def write_gif(video: Path, path: Path) -> None:
    """GitHub does not play video files in a README, so the README shows a GIF."""
    filters = (
        "fps=10,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-filter_complex", filters]
    subprocess.run([*command, str(path)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data/clicks"))
    parser.add_argument("--results", type=Path, default=Path("results/clicks"))
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()

    examples = [load_example(args.data, args.results, *entry) for entry in EXAMPLES]
    (args.output / "examples").mkdir(parents=True, exist_ok=True)
    for example in examples:
        draw_still(example).save(args.output / f"examples/{example.name}.jpg", quality=88)
    write_video((f for e in examples for f in animate(e)), args.output / "demo.mp4")
    write_gif(args.output / "demo.mp4", args.output / "demo.gif")


if __name__ == "__main__":
    main()
