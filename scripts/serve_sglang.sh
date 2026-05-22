#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-nvidia/Nemotron-Labs-Diffusion-VLM-8B}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT"
