# Nemotron Diffusion VLM H100 Test Repo

Small runner repo for testing [`nvidia/Nemotron-Labs-Diffusion-VLM-8B`](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-VLM-8B) on an H100 VM.

The model card describes this as a 9B-parameter BF16 image-text-to-text model with custom Transformers code. NVIDIA's example uses `transformers>=5.0.0`, `pillow`, `requests`, and `opencv-python`, and loads the model with `trust_remote_code=True`.

## What is included

- `scripts/chat_image.py`: direct Transformers sanity test for one image and prompt.
- `scripts/download_model.py`: pre-download the model snapshot into the Hugging Face cache.
- `scripts/check_gpu.py`: verify CUDA, GPU memory, and BF16 support.
- `scripts/serve_vllm.sh`: optional OpenAI-compatible vLLM server wrapper.
- `scripts/serve_sglang.sh`: optional SGLang server wrapper.
- `examples/request-vllm.json`: sample multimodal chat request.

## H100 VM prerequisites

- NVIDIA driver with CUDA support.
- Python 3.10 or newer.
- [`uv`](https://docs.astral.sh/uv/) for environment creation and dependency sync.
- Git and Git LFS are useful for normal ML workflows, though this repo itself does not store model weights.
- Hugging Face account/token if the model download requires authentication or license acceptance.

Check the model license before using it in your project. The Hugging Face card lists NVIDIA Source Code License (NSCLv1).

## Clone and install

```bash
git clone <your-repo-url> nemotron-vlm-test
cd nemotron-vlm-test
uv sync
```

This creates `.venv` and installs the direct Transformers test dependencies from `pyproject.toml`. The project maps `torch` and `torchvision` to the PyTorch CUDA 12.4 wheel index, which is the expected path for many H100 VM images.

If `uv` is not installed on the VM:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Activate the environment if you want to run commands directly:

```bash
source .venv/bin/activate
```

Or run commands through `uv run` without activation:

```bash
uv run python scripts/check_gpu.py
```

To install every optional serving dependency into the same environment, use:

```bash
uv sync --all-extras
```

For day-to-day testing, prefer plain `uv sync` first. vLLM and SGLang are large stacks and can have stricter dependency constraints than the direct Transformers runner.

If Hugging Face access requires a token:

```bash
export HF_TOKEN=hf_your_token_here
huggingface-cli login --token "$HF_TOKEN"
```

## Verify the GPU

```bash
uv run python scripts/check_gpu.py
```

On an H100 you should see CUDA available, the H100 device name, and BF16 support.

## Download the model

```bash
uv run python scripts/download_model.py
```

Optional pinned revision:

```bash
uv run python scripts/download_model.py --revision <commit-sha>
```

Optional local materialized snapshot:

```bash
uv run python scripts/download_model.py --local-dir ./model-cache/nemotron-vlm
```

## Run a direct image test

Use a local image:

```bash
uv run python scripts/chat_image.py /path/to/image.jpg \
  --prompt "Describe this image in detail."
```

Or use an HTTP image URL:

```bash
uv run python scripts/chat_image.py \
  "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg" \
  --prompt "Describe this image in one sentence."
```

Useful generation knobs:

```bash
uv run python scripts/chat_image.py /path/to/image.jpg \
  --prompt "What objects are visible?" \
  --max-new-tokens 256 \
  --steps 256 \
  --block-length 32 \
  --threshold 0.9
```

The default dtype is BF16, which is the expected H100 path.

## Optional: serve with vLLM

NVIDIA's Hugging Face card shows `vllm serve` as an available local app path.

Use a separate environment if vLLM dependency resolution conflicts with the direct Transformers test:

```bash
uv sync --extra vllm
./scripts/serve_vllm.sh
```

Call the OpenAI-compatible endpoint:

```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data @examples/request-vllm.json
```

## Optional: serve with SGLang

```bash
uv sync --extra sglang
./scripts/serve_sglang.sh
```

Call it on port `30000`:

```bash
curl -X POST "http://localhost:30000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data @examples/request-vllm.json
```

## Notes for H100 VMs

- The first run downloads model weights and custom code from Hugging Face.
- Keep `trust_remote_code=True`; NVIDIA's sample depends on repository code such as `image_processing.py`.
- If the VM has ephemeral storage, set `HF_HOME` to a persistent disk before downloading:

```bash
export HF_HOME=/mnt/models/huggingface
```

- If you run out of memory, lower `--max-new-tokens` and `--steps` first.
- For repeatable experiments, pin `--revision` to a Hugging Face commit SHA.

## Sources

- Hugging Face model card: <https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-VLM-8B>
