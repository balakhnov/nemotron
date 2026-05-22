#!/usr/bin/env python3
"""Run a single image-plus-text prompt against Nemotron Diffusion VLM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-VLM-8B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Local image path or http(s) URL.")
    parser.add_argument(
        "--prompt",
        default="Describe this image.",
        help="Question or instruction to ask about the image.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None, help="Optional model revision to pin.")
    parser.add_argument("--device", default="cuda", help="Torch device, usually cuda on H100.")
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Model and image tensor dtype.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.9)
    return parser.parse_args()


def normalize_image_ref(value: str) -> str:
    if value.startswith(("http://", "https://")):
        return value

    path = Path(value).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return str(path.resolve())


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def to_device(value: Any, device: str, dtype: torch.dtype | None = None) -> Any:
    if hasattr(value, "to"):
        kwargs: dict[str, Any] = {"device": device}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return value.to(**kwargs)
    return value


def load_model(model_id: str, revision: str | None, dtype: torch.dtype) -> Any:
    kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": True,
    }
    try:
        return AutoModel.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModel.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def main() -> None:
    args = parse_args()
    dtype = dtype_from_name(args.dtype)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Use an H100/A100 GPU VM or pass --device cpu.")

    snapshot_path = snapshot_download(repo_id=args.model_id, revision=args.revision)
    sys.path.insert(0, snapshot_path)

    from image_processing import process_messages  # type: ignore[import-not-found]

    image_ref = normalize_image_ref(args.image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_ref}},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=True,
    )
    model = load_model(args.model_id, args.revision, dtype)
    model = model.to(args.device)
    model.eval()

    batch = process_messages(tokenizer, messages, add_generation_prompt=True)
    prompt_ids = to_device(batch["input_ids"], args.device)
    pixel_values = to_device(batch["pixel_values"], args.device, dtype=dtype)

    with torch.inference_mode():
        generated = model.generate(
            prompt_ids,
            pixel_values=pixel_values,
            image_sizes=batch["image_sizes"],
            max_new_tokens=args.max_new_tokens,
            steps=args.steps,
            block_length=args.block_length,
            shift_logits=False,
            threshold=args.threshold,
            eos_token_id=tokenizer.eos_token_id,
        )

    if isinstance(generated, tuple):
        out_ids, nfe = generated
    else:
        out_ids, nfe = generated, None

    text = tokenizer.batch_decode(
        out_ids[:, prompt_ids.shape[1] :],
        skip_special_tokens=True,
    )[0]
    print(text.strip())
    if nfe is not None:
        print(f"[Num Function Eval (NFE)={nfe}]")


if __name__ == "__main__":
    main()
