import os
import subprocess

import modal

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
BATCH_MODEL_ID = "google/gemma-4-26B-A4B-it"

app = modal.App("private-llm")
weights_vol = modal.Volume.from_name("llm-weights-vol", create_if_missing=True)

download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "hf_transfer")
    .env({"HF_HOME": "/cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm", "huggingface_hub", "hf_transfer")
    .env(
        {
            "HF_HOME": "/cache/huggingface",
            "VLLM_CACHE_ROOT": "/cache/vllm",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)


@app.function(
    image=download_image,
    volumes={"/cache": weights_vol},
    timeout=1800,
)
def download_weights(model_id: str = DEFAULT_MODEL_ID) -> str:
    """Download Hugging Face weights on CPU into llm-weights-vol."""
    from huggingface_hub import snapshot_download

    local_path = snapshot_download(model_id)
    weights_vol.commit()
    print(f"Downloaded {model_id} to {local_path}")
    return local_path


def build_vllm_cmd(
    model_id: str,
    api_key: str,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
) -> list[str]:
    """Build vLLM serve CLI args with model-family flags for Qwen, Mistral 3.2, and Gemma 4."""
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--api-key",
        api_key,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--disable-log-requests",
    ]
    low = model_id.lower()
    if "mistral-small-3" in low or "mistral3" in low:
        cmd.extend(["--tokenizer_mode", "mistral", "--config_format", "mistral", "--load_format", "mistral"])
    elif "gemma-4" in low:
        cmd.extend(["--limit-mm-per-prompt", '{"image": 0, "audio": 0}', "--reasoning-parser", "gemma4"])
        if "fp8" not in low:
            cmd.extend(["--quantization", "fp8", "--kv-cache-dtype", "fp8"])
    elif "qwen3-14b-fp8" in low:
        cmd.extend(["--kv-cache-dtype", "fp8"])
    elif "qwen3" in low and "awq" in low:
        cmd.extend(["--dtype", "half"])
    return cmd


@app.function(
    image=vllm_image,
    gpu="L4",
    volumes={"/cache": weights_vol},
    secrets=[modal.Secret.from_name("private-llm-secret")],
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=600,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=300)
def serve() -> None:
    """Serve OpenAI-compatible vLLM chat completions behind PRIVATE_LLM_API_KEY."""
    api_key = os.environ["PRIVATE_LLM_API_KEY"].strip()
    if not api_key:
        raise RuntimeError("PRIVATE_LLM_API_KEY must be non-empty.")

    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    subprocess.Popen(build_vllm_cmd(model_id, api_key))


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={"/cache": weights_vol},
    secrets=[modal.Secret.from_name("private-llm-secret")],
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=900,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=360)
def serve_batch() -> None:
    """Serve OpenAI-compatible vLLM chat completions on L40S for daily batch & profile sync."""
    api_key = os.environ["PRIVATE_LLM_API_KEY"].strip()
    if not api_key:
        raise RuntimeError("PRIVATE_LLM_API_KEY must be non-empty.")

    model_id = os.environ.get("BATCH_MODEL_ID", BATCH_MODEL_ID)
    subprocess.Popen(build_vllm_cmd(model_id, api_key))
