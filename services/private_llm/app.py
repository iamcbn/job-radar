import os
import subprocess

import modal

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct-AWQ"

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
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--api-key",
        api_key,
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--disable-log-requests",
    ]
    subprocess.Popen(cmd)
