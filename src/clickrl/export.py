"""Merge a trained LoRA into the GGUF blend, so that llama.cpp can run it.

python -m clickrl.export --lora outputs/lora/sft_grpo.pt --output models/sft_grpo.gguf
"""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize, quantize

GGUF_NAMES = {
    "mlp.down_proj": "ffn_down",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
}


def weight_deltas(lora: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """The change the LoRA makes to each weight, keyed by GGUF tensor name."""
    deltas = {}
    for name, a in lora.items():
        match = re.search(r"layers\.(\d+)\.(\w+\.\w+)\.lora_A", name)
        if match:
            layer, module = match.groups()
            b = lora[name.replace("lora_A", "lora_B")]
            deltas[f"blk.{layer}.{GGUF_NAMES[module]}.weight"] = (b.float() @ a.float()).numpy()
    return deltas


def merge(base: Path, lora: Path, output: Path) -> None:
    deltas = weight_deltas(torch.load(lora, map_location="cpu"))
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base, output)
    reader = GGUFReader(output, "r+")  # memory-mapped, so assignments edit the file in place
    for tensor in reader.tensors:
        delta = deltas.pop(tensor.name, None)
        if delta is None:
            continue
        weight = dequantize(tensor.data, tensor.tensor_type) + delta
        tensor.data[...] = quantize(weight.astype(np.float32), tensor.tensor_type)
    if deltas:
        raise ValueError(f"LoRA layers missing from {base}: {sorted(deltas)}")
    reader.data.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", type=Path, default=Path("models/blend.gguf"))
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base, args.lora, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
