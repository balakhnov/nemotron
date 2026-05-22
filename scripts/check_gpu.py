#!/usr/bin/env python3
"""Print the CUDA details that matter before loading the VLM."""

from __future__ import annotations

import torch


def main() -> None:
    print(f"torch: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"cuda version: {torch.version.cuda}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Run this on a GPU VM with NVIDIA drivers.")

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        total_gib = props.total_memory / 1024**3
        bf16 = torch.cuda.is_bf16_supported()
        print(f"gpu {index}: {props.name}, {total_gib:.1f} GiB, bf16 supported: {bf16}")


if __name__ == "__main__":
    main()
