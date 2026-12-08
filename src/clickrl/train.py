"""Train the click LoRA with supervised fine-tuning (sft) or reinforcement learning (grpo).

python -m clickrl.train sft  --name sft
python -m clickrl.train grpo --name sft_grpo --init outputs/lora/sft.pt --lr 3e-5
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from clickrl import grpo
from clickrl.clicks import format_answer, reward
from clickrl.model import ClickModel

WARMUP_STEPS = 20


@dataclass
class StepLog:
    step: int
    value: float  # mean loss (sft) or mean reward (grpo)
    groups_with_signal: int
    grad_norm: float


def learning_rate(step: int, steps: int, peak: float) -> float:
    """Linear warmup, with cosine decay to 10% of the peak."""
    cosine = 0.5 * (1 + math.cos(math.pi * step / steps))
    return peak * min(1, step / WARMUP_STEPS) * (0.1 + 0.9 * cosine)


def sft_backward(model: ClickModel, prompt: dict, box: list[float], scale: float) -> float:
    tokens, mask = model.encode_answer(format_answer(box))
    loss = -model.logprobs(prompt, tokens, mask).sum() / mask.sum()
    (loss * scale).backward()
    return loss.item()


def grpo_backward(
    model: ClickModel, prompt: dict, box: list[float], scale: float, group: int, micro_batch: int
) -> tuple[float, bool]:
    """Returns the group's mean reward and whether it contributed a gradient."""
    answers, mask, texts = model.sample(prompt, group)
    rewards = torch.tensor([reward(text, box) for text in texts], device=model.device)
    if not grpo.has_signal(rewards):
        return rewards.mean().item(), False

    group_advantages = grpo.advantages(rewards)
    for start in range(0, group, micro_batch):
        part = slice(start, start + micro_batch)
        logprobs = model.logprobs(prompt, answers[part], mask[part])
        loss = grpo.policy_loss(logprobs, mask[part], group_advantages[part])
        (loss / group * scale).backward()
    return rewards.mean().item(), True


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = ClickModel(args.base, args.init, args.device)
    parameters = model.parameters()
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)

    examples = json.loads((args.data / "train.json").read_text(encoding="utf-8"))
    random.shuffle(examples)

    logs: list[StepLog] = []
    lora_path = args.output / f"{args.name}.pt"
    start = time.time()
    for step in range(1, args.steps + 1):
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate(step, args.steps, args.lr)

        values, groups_with_signal = [], 0
        for i in range(args.prompts):
            example = examples[((step - 1) * args.prompts + i) % len(examples)]
            prompt = model.encode(args.data / example["image"], example["instruction"])
            scale = 1 / args.prompts
            if args.mode == "sft":
                values.append(sft_backward(model, prompt, example["box"], scale))
            else:
                mean_reward, has_signal = grpo_backward(
                    model, prompt, example["box"], scale, args.group, args.micro_batch
                )
                values.append(mean_reward)
                groups_with_signal += has_signal

        grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        if args.mode == "sft" or groups_with_signal:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        logs.append(StepLog(step, sum(values) / len(values), groups_with_signal, grad_norm))
        if step <= 2 or step % 10 == 0:
            print_progress(logs[-10:], args, (time.time() - start) / step)
        if step % 20 == 0 or step == args.steps:
            model.save_lora(lora_path)
            lora_path.with_suffix(".json").write_text(json.dumps([asdict(log) for log in logs]))
    print(f"Saved {lora_path}")


def print_progress(recent: list[StepLog], args: argparse.Namespace, seconds: float) -> None:
    mean = sum(log.value for log in recent) / len(recent)
    line = f"step {recent[-1].step}/{args.steps}  {seconds:.1f}s/step  "
    if args.mode == "sft":
        line += f"loss {mean:.3f}"
    else:
        signal = sum(log.groups_with_signal for log in recent)
        line += f"reward {mean:.3f}  groups with signal {signal}/{len(recent) * args.prompts}"
    print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["sft", "grpo"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--init", type=Path, help="LoRA to continue from")
    parser.add_argument("--base", type=Path, default=Path("models/blend"))
    parser.add_argument("--data", type=Path, default=Path("data/clicks"))
    parser.add_argument("--output", type=Path, default=Path("outputs/lora"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--prompts", type=int, default=4, help="prompts per step")
    parser.add_argument("--group", type=int, default=8, help="sampled answers per prompt (grpo)")
    parser.add_argument("--micro-batch", type=int, default=4, help="answers per backward (grpo)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
