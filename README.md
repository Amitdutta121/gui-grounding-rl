# GUI Grounding with RL

I fine-tuned a 0.8B vision-language model to click on things: you give it a screenshot and an
instruction, and it returns a point. SFT followed by GRPO took it from 72.6% to 81.7% on
[ScreenSpot-v2](https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2), on a single RTX 3080
(10 GB).

![The model's clicks before and after training, in seven screenshots](assets/demo.gif)

These are the model's real answers on
[ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) screenshots, with the
cursor animated between them ([mp4](assets/demo.mp4)).

## Results

| ScreenSpot-v2 (1,272 tasks) | Accuracy | Gain (95% CI) |
|---|---|---|
| Starting model | 72.6% | |
| GRPO | 77.0% | +4.5 (2.4 to 6.7) |
| SFT | 77.1% | +4.6 (2.2 to 7.0) |
| SFT → SFT (control) | 78.2% | +5.7 (3.3 to 8.1) |
| **SFT → GRPO** | **81.7%** | **+9.1 (7.0 to 11.4)** |

The control matters here. SFT → GRPO had twice the training of plain SFT, so I also ran SFT → SFT
with the same examples and step count. GRPO still won by 3.5 points (2.0 to 4.9).

I also checked that click training didn't hurt the model elsewhere. Averaged over seven general
vision benchmarks it changed by -0.3 points (-0.9 to 0.2), and none of them dropped significantly.

ScreenSpot-Pro is much harder (professional apps, tiny targets). I ran 312 of its 1,581 tasks:

| ScreenSpot-Pro sample | Starting model | SFT → SFT | SFT → GRPO |
|---|---|---|---|
| Normal resolution (0.9 MP) | 10.6% | 13.5% | **17.3%** |
| Two-pass zoom | 17.0% | 26.0% | **26.9%** |
| High resolution (3.7 MP) | 29.5% | 42.9% | **44.9%** |

All of the gain is on text targets. Icons stayed at 13.4% at high resolution. GRPO only beats SFT
significantly at normal resolution, which is what it was trained on.

### Examples

Red cross: before training. Green dot: after SFT and GRPO.

| | |
|---|---|
| ![Blender: clicks UV Sphere after training](assets/examples/blender.jpg) | ![VS Code: clicks Python 3.9.13 after training](assets/examples/vscode.jpg) |
| ![Zoom: clicks New meeting after training](assets/examples/zoom.jpg) | ![Word: clicks the Alignment menu after training](assets/examples/word.jpg) |
| ![PowerPoint: clicks Flip Vertical after training](assets/examples/powerpoint.jpg) | ![Excel: clicks Format Cells after training](assets/examples/excel.jpg) |

I picked these by hand. Over the whole sample at high resolution, training fixed 58 tasks, broke 10,
and left 162 wrong. It still misses most icons:

<img src="assets/examples/blender_miss.jpg" width="50%" alt="Blender: both models miss the blur tool icon">

The saved model outputs are in `results/`, so you can recompute the numbers without a GPU:

```bash
pip install -e .
python -m clickrl.report
```

## How it works

The starting model is a 50/50 weight average of
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and
[VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M), with Qwen's vision encoder.
VisionPsy2 is better overall but worse at counting. Averaging the two brings counting back (67.8% to
75.8% on CountBenchQA) and costs 0.5 points on the seven-benchmark mean.

For SFT, a rank-32 LoRA on the language model learns to output the center of the target box. The
vision encoder is frozen.

For GRPO, the model samples eight answers per screenshot. An answer gets reward 1 if it is valid JSON
with a single point inside the box, and 0 otherwise. The loss is in
[`grpo.py`](src/clickrl/grpo.py).

## Two bugs worth knowing about

My first reward just looked for two numbers in the output, and GRPO found the loophole. It drifted to
answers like `{"point_2d": ["179, 412]`, which scored 77.1% without a single valid JSON answer in
1,272. The [reward](src/clickrl/clicks.py) now requires valid JSON.

The training set (WaveUI) also contained 176 ScreenSpot items and 9 near-copies of test screenshots.
[`prepare_clicks.py`](src/clickrl/prepare_clicks.py) filters them out.

## Reproducing

You need Linux or WSL with a 10 GB NVIDIA GPU for training, and
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` on your `PATH` for evaluation.

```bash
pip install -e ".[train]"

# Models
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen
hf download qvac/VisionPsy2-850M --local-dir models/visionpsy
hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-BF16.gguf mmproj-BF16.gguf --local-dir models
hf download qvac/VisionPsy2-850M-GGUF VisionPsy2-850M-bf16.gguf --local-dir models
mv models/mmproj-BF16.gguf models/qwen-mmproj.gguf
python -m clickrl.blend hf --qwen models/qwen --visionpsy models/visionpsy --output models/blend
python -m clickrl.blend gguf --qwen models/Qwen3.5-0.8B-BF16.gguf \
    --visionpsy models/VisionPsy2-850M-bf16.gguf --output models/blend.gguf

# Data (about 5 GB of downloads)
python -m clickrl.prepare_clicks

# Train
python -m clickrl.train sft  --name sft
python -m clickrl.train grpo --name sft_grpo --init outputs/lora/sft.pt --lr 3e-5

# Evaluate
python -m clickrl.export --lora outputs/lora/sft_grpo.pt --output models/sft_grpo.gguf
python -m clickrl.eval_clicks --name sft_grpo --model models/sft_grpo.gguf --split screenspot_v2
python -m clickrl.eval_vision --name sft_grpo --model models/sft_grpo.gguf
```

<details>
<summary>The other runs</summary>

```bash
python -m clickrl.train grpo --name grpo --lr 3e-5
python -m clickrl.train sft  --name sft_sft --init outputs/lora/sft.pt --lr 3e-5

# ScreenSpot-Pro
python -m clickrl.prepare_pro sample
python -m clickrl.eval_clicks --name sft_grpo --model models/sft_grpo.gguf --split pro_normal
python -m clickrl.eval_clicks --name sft_grpo --model models/sft_grpo.gguf --split pro_high
python -m clickrl.prepare_pro zoom --name sft_grpo
python -m clickrl.eval_clicks --name sft_grpo --model models/sft_grpo.gguf --split pro_zoom_sft_grpo
```

`grpo_v1` in `results/` is the run with the flawed reward, kept as evidence. It used the default
learning rate, 1e-4.

</details>

To rebuild the video and example images, install ffmpeg, run `python -m clickrl.prepare_pro sample`,
then `python -m clickrl.demo`.

To run the tests: `pip install -e ".[dev]"`, then `pytest`.

## Limitations

I only trained each method once, so the intervals cover test-set noise but not seed-to-seed
variation. By the end of GRPO only about one group in ten had both hits and misses, so most samples
gave no gradient. And the ScreenSpot-Pro numbers are from a subset, so don't compare them with the
leaderboard.

## License

MIT for the code. Models and datasets keep their own licenses;
[WaveUI](https://huggingface.co/datasets/agentsea/wave-ui-25k) doesn't list one.
