"""Build the starting model: the 50/50 average of Qwen3.5-0.8B and VisionPsy2-850M.

Only the language models are averaged. The vision encoder is Qwen's. Training needs the
Hugging Face version of the blend and llama.cpp needs the GGUF version.

    python -m clickrl.blend hf --qwen models/qwen --visionpsy models/visionpsy \
        --output models/blend
    python -m clickrl.blend gguf --qwen models/qwen.gguf --visionpsy models/visionpsy.gguf \\
        --output models/blend.gguf
"""

import argparse
import shutil
from pathlib import Path


def load_safetensors(folder: Path) -> dict:
    from safetensors.torch import load_file

    tensors = {}
    for path in sorted(folder.glob("*.safetensors")):
        tensors.update(load_file(path))
    if not tensors:
        raise FileNotFoundError(f"No .safetensors files in {folder}")
    return tensors


def blend_hf(qwen: Path, visionpsy: Path, output: Path) -> None:
    import torch
    from safetensors.torch import save_file

    q, v = load_safetensors(qwen), load_safetensors(visionpsy)
    blended = {
        name: q[name].clone()
        if "visual" in name
        else (0.5 * q[name].float() + 0.5 * v[name].float()).to(torch.bfloat16)
        for name in v
    }
    output.mkdir(parents=True, exist_ok=True)
    for path in qwen.iterdir():
        if path.is_file() and not path.name.endswith((".safetensors", "index.json")):
            shutil.copy(path, output)
    save_file(blended, output / "model.safetensors", metadata={"format": "pt"})


def blend_gguf(qwen: Path, visionpsy: Path, output: Path) -> None:
    from gguf import GGMLQuantizationType, GGUFReader
    from gguf.quants import dequantize, quantize

    q = {tensor.name: tensor for tensor in GGUFReader(qwen).tensors}
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(visionpsy, output)
    reader = GGUFReader(output, "r+")  # memory-mapped, so assignments edit the file in place
    for tensor in reader.tensors:
        other = q[tensor.name]
        average = 0.5 * dequantize(tensor.data, tensor.tensor_type) + 0.5 * dequantize(
            other.data, other.tensor_type
        )
        if tensor.tensor_type == GGMLQuantizationType.F32:
            tensor.data[...] = average
        else:
            tensor.data[...] = quantize(average, tensor.tensor_type)
    reader.data.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("format", choices=["hf", "gguf"])
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--visionpsy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build = blend_hf if args.format == "hf" else blend_gguf
    build(args.qwen, args.visionpsy, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
