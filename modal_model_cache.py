"""Stage the two public pinned checkpoints on a CPU Modal container."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modal

from molrl.model_cache import MOUNT_PATH, THINKING_MODEL, THINKING_REVISION, VOLUME_NAME, checkpoint_directory


CUTOFF = datetime(2026, 11, 17, 14, tzinfo=timezone.utc)
TIMEOUT = 2400
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "huggingface-hub[hf_xet]==0.36.0",
).add_local_python_source("molrl")
app = modal.App("qwen-pinned-weight-cache")
MODELS = (("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
          (THINKING_MODEL, THINKING_REVISION))


def check_deadline():
    if datetime.now(timezone.utc) + timedelta(seconds=TIMEOUT + 60) >= CUTOFF:
        raise RuntimeError("Too little time remains for a bounded checkpoint staging run.")


@app.function(image=image, cpu=(2, 2), memory=(4096, 4096), timeout=TIMEOUT,
              max_containers=1, retries=0, volumes={MOUNT_PATH: volume})
def stage():
    from huggingface_hub import snapshot_download

    check_deadline()
    for model, revision in MODELS:
        path = checkpoint_directory(model, revision)
        ready = path / ".molrl-ready"
        if ready.is_file():
            continue
        snapshot_download(model, revision=revision, local_dir=path, max_workers=4,
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])
        index = path / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not all((path / f).is_file() for f in {"config.json", "tokenizer.json", *shards}):
            raise RuntimeError(f"Incomplete snapshot for {model} at {revision}")
        ready.write_text(f"{model}@{revision}\n")
        volume.commit()
        print(f"Ready {model}@{revision}", flush=True)


@app.local_entrypoint()
def main():
    check_deadline()
    stage.remote()
