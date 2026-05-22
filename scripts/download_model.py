#!/usr/bin/env python3
"""Download the model snapshot into the local Hugging Face cache."""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download


DEFAULT_MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-VLM-8B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Optional directory for a materialized snapshot. If omitted, uses the HF cache.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional branch, tag, or commit SHA to pin the download.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        local_dir=args.local_dir,
    )
    print(path)


if __name__ == "__main__":
    main()
