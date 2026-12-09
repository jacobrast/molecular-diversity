"""Paths for the optional Modal cache of pinned public Qwen checkpoints."""

from pathlib import Path


MOUNT_PATH = "/qwen-model-cache"
VOLUME_NAME = "molrl-qwen-model-cache"
THINKING_MODEL = "Qwen/Qwen3-4B-Thinking-2507"
THINKING_REVISION = "768f209d9ea81521153ed38c47d515654e938aea"


def checkpoint_directory(model_name: str, revision: str) -> Path:
    return Path(MOUNT_PATH) / model_name.replace("/", "--") / revision


def cached_generation(settings: dict) -> dict:
    path = checkpoint_directory(settings["model_name"], settings["revision"])
    if (path / ".molrl-ready").is_file():
        return {**settings, "checkpoint_path": path, "local_files_only": True}
    return settings
