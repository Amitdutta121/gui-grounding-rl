"""The trainable model: a frozen base with a LoRA on the language model only."""

from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from clickrl.clicks import format_prompt

LORA_TARGETS = (
    r".*language_model\.layers\.\d+\."
    r"(mlp\.(up|down|gate)_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(q|k|v|o)_proj)"
)
LORA_RANK = 32
MAX_ANSWER_TOKENS = 48


class ClickModel:
    def __init__(self, base: Path, init: Path | None = None, device: str = "cuda"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(base)
        self.tokenizer = self.processor.tokenizer
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

        model = AutoModelForImageTextToText.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        # alpha = rank, so the LoRA is applied at scale 1. export.py relies on this.
        config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK, target_modules=LORA_TARGETS)
        self.model = get_peft_model(model, config)
        for parameter in self.parameters():
            parameter.data = parameter.data.float()
        if init:
            self._load_lora(init)

        self.base = self.model.get_base_model()
        # Without checkpointing, training does not fit in 10 GB.
        self.base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.train()

    def parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def _lora_state(self) -> dict[str, torch.nn.Parameter]:
        return {name: p for name, p in self.model.named_parameters() if p.requires_grad}

    def _load_lora(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu")
        if state.keys() != self._lora_state().keys():
            raise ValueError(f"{path} does not match this model's LoRA layers")
        self.model.load_state_dict(state, strict=False)

    def save_lora(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({n: p.detach().half().cpu() for n, p in self._lora_state().items()}, path)

    def encode(self, image_path: Path, instruction: str) -> dict[str, torch.Tensor]:
        content = [{"type": "image"}, {"type": "text", "text": format_prompt(instruction)}]
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        with Image.open(image_path) as image:
            inputs = self.processor(text=[text], images=[image.convert("RGB")], return_tensors="pt")
        return inputs.to(self.device)

    def encode_answer(self, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids and mask of a target answer, ending with EOS."""
        tokens = self.tokenizer(
            answer + "<|im_end|>", return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        return tokens, torch.ones_like(tokens, dtype=torch.float)

    @torch.no_grad()
    def sample(
        self, prompt: dict[str, torch.Tensor], n: int
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Sample n answers at temperature 1. Returns token ids, mask, and decoded text."""
        self.model.eval()
        with torch.autocast(self.device, torch.bfloat16):
            output = self.model.generate(
                **prompt,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                num_return_sequences=n,
                max_new_tokens=MAX_ANSWER_TOKENS,
                eos_token_id=self.eos,
                pad_token_id=self.tokenizer.pad_token_id,
                use_cache=True,
            )
        self.model.train()

        answers = output[:, prompt["input_ids"].shape[1] :]
        mask = answer_mask(answers, self.eos)
        texts = [
            self.tokenizer.decode(tokens[keep.bool()], skip_special_tokens=True)
            for tokens, keep in zip(answers, mask, strict=True)
        ]
        return answers, mask, texts

    def logprobs(
        self, prompt: dict[str, torch.Tensor], answers: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Log-probability of each answer token, with gradients. Masked tokens are 0."""
        n = len(answers)
        prompt_length = prompt["input_ids"].shape[1]
        input_ids = torch.cat([prompt["input_ids"].repeat(n, 1), answers], dim=1)
        attention_mask = torch.ones_like(input_ids)
        attention_mask[:, prompt_length:] = mask.long()
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": prompt["pixel_values"].repeat(n, 1),
            "image_grid_thw": prompt["image_grid_thw"].repeat(n, 1),
        }
        if "mm_token_type_ids" in prompt:
            batch["mm_token_type_ids"] = torch.cat(
                [prompt["mm_token_type_ids"].repeat(n, 1), torch.zeros_like(answers)], dim=1
            )

        with torch.autocast(self.device, torch.bfloat16):
            hidden = self.base.model(**batch, use_cache=False).last_hidden_state
        # Compute logits only where they predict an answer token.
        logits = self.base.lm_head(hidden[:, prompt_length - 1 : -1].to(torch.bfloat16))
        logprobs = F.log_softmax(logits.float(), dim=-1)
        return logprobs.gather(-1, answers[..., None]).squeeze(-1) * mask


def answer_mask(answers: torch.Tensor, eos: int) -> torch.Tensor:
    """1 for tokens up to and including the first EOS, 0 after it."""
    is_eos = (answers == eos).long()
    eos_before = is_eos.cumsum(1) - is_eos
    return (eos_before == 0).float()
