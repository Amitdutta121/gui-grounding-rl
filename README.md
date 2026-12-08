# Teaching a 0.8B vision model to click

Given a screenshot and an instruction, this model returns the point to click. Supervised
fine-tuning (SFT) followed by reinforcement learning (GRPO) raised its accuracy on
[ScreenSpot-v2](https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2) **from 72.6% to 81.7%**,
trained on one 10 GB RTX 3080.

![Blender screenshot: before training the model clicks empty space, after training it clicks UV Sphere](assets/click_example.png)

*Instruction: "Generate a spherical mesh." Cropped for display. Screenshot from
[ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro).*

## Results

| ScreenSpot-v2 (1,272 tasks) | Accuracy | Gain (95% CI) |
|---|---|---|
| Starting model | 72.6% | |
| GRPO | 77.0% | +4.5 (2.4 to 6.7) |
| SFT | 77.1% | +4.6 (2.2 to 7.0) |
| SFT, then more SFT (control) | 78.2% | +5.7 (3.3 to 8.1) |
| **SFT, then GRPO** | **81.7%** | **+9.1 (7.0 to 11.4)** |

- **RL helped beyond extra training.** With the same examples and number of steps, a GRPO second
  stage beat an SFT second stage by 3.5 points (2.0 to 4.9).
- **Nothing else broke.** On seven general vision benchmarks, the final model's average moved by
  −0.3 points (−0.9 to 0.2), with no significant drop on any of them.

On a sample of 312 of ScreenSpot-Pro's 1,581 tasks, which use professional apps and tiny targets:

| ScreenSpot-Pro sample | Starting model | SFT, then SFT | SFT, then GRPO |
|---|---|---|---|
| Normal resolution (0.9 MP) | 10.6% | 13.5% | **17.3%** |
| Two-pass zoom | 17.0% | 26.0% | **26.9%** |
| High resolution (3.7 MP) | 29.5% | 42.9% | **44.9%** |

The gain is all in text targets. At high resolution, accuracy on icons stayed at 13.4%. GRPO's edge
over SFT is significant only at normal resolution, the size used in training.

To recompute every number from the saved model outputs, without a GPU:

```bash
pip install -e .
python -m clickrl.report
```

## How it works

1. **Starting model.** The 50/50 weight average of two related models,
   [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and
   [VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M), with Qwen's vision encoder.
   VisionPsy2 is stronger overall but worse at counting. The average restores counting (67.8% to
   75.8% on CountBenchQA) at a cost of 0.5 points on the seven-benchmark mean.
2. **SFT.** A LoRA on the language model learns to output the center of the target. The vision
   encoder stays frozen.
3. **GRPO.** The model makes eight attempts at each screenshot. An attempt earns 1 if it is valid
   JSON with one point inside the target, and 0 otherwise. Each attempt is compared with its own
   group's average, so no value model is needed. See [`grpo.py`](src/clickrl/grpo.py).

### What went wrong along the way

- **Reward hacking.** The first reward only looked for two numbers in the output. GRPO drifted into
  answers like `{"point_2d": ["179, 412]`, which scored 77.1% while *none* of the 1,272 was valid
  JSON. The [reward](src/clickrl/clicks.py) now requires valid JSON.
- **Test leakage.** The training dataset contained 176 ScreenSpot items, plus 9 screenshots nearly
  identical to test ones. [`prepare_clicks.py`](src/clickrl/prepare_clicks.py) removes both.

## Reproduce it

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

To run the tests: `pip install -e ".[dev]"`, then `pytest`.

## Limits

- **One training run per method.** The intervals cover the test questions, not variation between
  runs.
- **GRPO ran out of variety.** By the end, only about one example in ten had both hits and misses
  among its eight attempts, so most taught the model nothing.
- **The ScreenSpot-Pro numbers come from a sample,** so they are not comparable with its
  leaderboard.
- **It clicks, but it does not plan.** It handles one instruction at a time.

## License

The code is [MIT](LICENSE) licensed. The models and datasets keep their own licenses.
[WaveUI](https://huggingface.co/datasets/agentsea/wave-ui-25k), the training data, does not list
one, so check before using a model trained on it.
