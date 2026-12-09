from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol


def extract_smiles(raw_output: str) -> str | None:
    """Apply a conservative, deterministic one-SMILES response parser.

    Qwen thinking blocks and Markdown fences are removed. The first non-empty
    remaining line is accepted only as a single token, optionally prefixed by
    ``SMILES:``. We do not search explanatory prose for a favorable substring.
    """
    text = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL | re.IGNORECASE)
    text = text.strip()
    fenced = re.search(r"```(?:smiles)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    candidate = re.sub(r"^SMILES\s*:\s*", "", lines[0], flags=re.IGNORECASE).strip()
    candidate = candidate.strip("`'\"")
    if not candidate or any(char.isspace() for char in candidate):
        return None
    return candidate


@dataclass(frozen=True)
class GenerationResult:
    raw_output: str
    generation_error: str | None = None
    prompt_used: str | None = None
    final_output: str | None = None
    output_tokens: int | None = None
    reasoning_complete: bool | None = None
    reasoning_forced: bool | None = None
    batch_seed: int | None = None
    batch_index: int | None = None
    input_tokens: int | None = None
    truncated: bool | None = None
    sampled_token_ids: tuple[int, ...] | None = None
    prompt_token_ids: tuple[int, ...] | None = None

    @property
    def text_for_scoring(self) -> str:
        return self.raw_output if self.final_output is None else self.final_output


def final_answer_tokens(tokens: list[int], thinking_end: int) -> list[int] | None:
    for index in range(len(tokens) - 1, -1, -1):
        if tokens[index] == thinking_end:
            return tokens[index + 1 :]
    return None


def strict_reasoning_answer(tokens: list[int], thinking_start: int, thinking_end: int):
    """Split on the first closure and reject a reopened or repeated boundary."""
    try:
        boundary = tokens.index(thinking_end)
    except ValueError:
        return None, len(tokens), False
    answer = tokens[boundary + 1:]
    malformed = thinking_start in answer or thinking_end in answer
    return None if malformed else answer, boundary, malformed


def forced_reasoning_positions(tokens: list[int], thinking_end: int, reasoning_budget: int,
                               answer_budget: int, forced_eos: int) -> list[int]:
    """Identify deterministic actions inserted by the two budget processors."""
    try:
        boundary = tokens.index(thinking_end)
    except ValueError:
        return []
    if boundary > reasoning_budget:
        raise ValueError("Reasoning boundary exceeded the forced budget")
    forced = [boundary] if boundary == reasoning_budget else []
    answer_end = boundary + 1 + answer_budget
    if answer_end < len(tokens):
        if tokens[answer_end] != forced_eos:
            raise ValueError("Expected forced end-of-sequence after the answer budget")
        forced.append(answer_end)
    return forced


class ThinkingBudget:
    def __init__(self, prompt_tokens, reasoning_tokens, end_token):
        self.prompt_tokens = prompt_tokens
        self.reasoning_tokens = reasoning_tokens
        self.end_token = end_token

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_tokens + self.reasoning_tokens:
            still_thinking = ~(input_ids[:, self.prompt_tokens:] == self.end_token).any(dim=1)
            scores[still_thinking] = float("-inf")
            scores[still_thinking, self.end_token] = 0.0
        return scores


class DelayedThinkingTag:
    """Insert a marker at a fixed sampled position in rows still thinking."""

    def __init__(self, prompt_tokens, start, marker, thinking_end):
        self.prompt_tokens = prompt_tokens
        self.start = start
        self.marker = marker
        self.thinking_end = thinking_end

    def __call__(self, input_ids, scores):
        offset = input_ids.shape[1] - self.prompt_tokens - self.start
        if 0 <= offset < len(self.marker):
            prefix = input_ids[:, self.prompt_tokens:self.prompt_tokens + self.start]
            still_thinking = ~(prefix == self.thinking_end).any(dim=1)
            scores[still_thinking] = float("-inf")
            scores[still_thinking, self.marker[offset]] = 0.0
        return scores


class FinalAnswerBudget:
    """Terminate at the answer budget after a generated reasoning boundary."""

    def __init__(self, prompt_tokens, answer_tokens, thinking_end_token, eos_token):
        self.prompt_tokens = prompt_tokens
        self.answer_tokens = answer_tokens
        self.thinking_end_token = thinking_end_token
        self.eos_token = eos_token

    def __call__(self, input_ids, scores):
        cutoff = input_ids.shape[1] - self.answer_tokens
        if cutoff > self.prompt_tokens:
            answered = (input_ids[:, self.prompt_tokens:cutoff] == self.thinking_end_token).any(dim=1)
            scores[answered] = float("-inf")
            scores[answered, self.eos_token] = 0.0
        return scores


class Generator(Protocol):
    model_name: str
    settings: dict[str, object]

    def generate(self, prompt: str, *, task_id: str, attempt: int, seed: int) -> GenerationResult:
        ...


class FixtureGenerator:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.outputs: dict[str, list[str]] = json.loads(self.path.read_text())
        self.model_name = f"fixture:{self.path.name}"
        self.settings = {"backend": "fixture", "fixture_path": str(self.path)}

    def generate(self, prompt: str, *, task_id: str, attempt: int, seed: int) -> GenerationResult:
        del prompt, seed
        try:
            task_outputs = self.outputs[task_id] if task_id in self.outputs else self.outputs["__default__"]
            return GenerationResult(raw_output=task_outputs[attempt - 1])
        except (KeyError, IndexError) as exc:
            return GenerationResult(raw_output="", generation_error=f"fixture lookup failed: {exc}")



class TransformersQwenGenerator:
    """Lazy optional backend for local Hugging Face Qwen instruction checkpoints."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str = "main",
        local_files_only: bool = True,
        device: str = "auto",
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_new_tokens: int = 64,
        thinking: bool = False,
        thinking_budget_tokens: int | None = None,
        adapter_path: Path | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The transformers backend needs the optional dependencies: "
                "uv sync --extra transformers"
            ) from exc

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = (
            torch.float16
            if device == "mps" or device.startswith("cuda")
            else torch.float32
        )
        self._torch = torch
        self._device = device
        self._thinking = thinking
        if thinking_budget_tokens is not None and (
            not thinking or not 0 < thinking_budget_tokens < max_new_tokens - 1
        ):
            raise ValueError("A separate thinking budget needs thinking mode and room for an answer")
        self._thinking_budget_tokens = thinking_budget_tokens
        model_source = checkpoint_path or model_name
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_source, revision=revision, local_files_only=local_files_only
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model_source,
            revision=revision,
            local_files_only=local_files_only,
            dtype=dtype,
        ).to(device)
        self._model.eval()
        self.model_name = model_name
        self.settings = {
            "backend": "transformers",
            "revision": revision,
            "local_files_only": local_files_only,
            "device": device,
            "dtype": str(dtype),
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "thinking": thinking,
        }
        if checkpoint_path is not None:
            self.settings["checkpoint_local_cache"] = str(checkpoint_path)
        if thinking_budget_tokens is not None:
            self.settings["thinking_budget_tokens"] = thinking_budget_tokens
        if adapter_path is not None:
            from peft import PeftModel

            with (adapter_path / "adapter_model.safetensors").open("rb") as weights:
                self.settings["adapter_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
            self._model = PeftModel.from_pretrained(self._model, adapter_path, is_trainable=False)
            self._model.eval()
        self._max_new_tokens = max_new_tokens
        self.set_sampling(temperature=temperature, top_p=top_p)

    @classmethod
    def from_loaded(cls, model, tokenizer, *, model_name, revision, temperature, top_p, max_new_tokens,
                    top_k=None, record_tokens=False):
        import torch

        generator = cls.__new__(cls)
        generator._torch = torch
        generator._model = model
        generator._tokenizer = tokenizer
        generator._device = str(model.device)
        generator._thinking = False
        generator._thinking_budget_tokens = None
        generator._max_new_tokens = max_new_tokens
        generator.model_name = model_name
        generator.settings = {
            "backend": "transformers", "revision": revision, "device": generator._device,
            "dtype": str(model.dtype), "max_new_tokens": max_new_tokens, "thinking": False,
        }
        if top_k is not None:
            generator.settings["top_k"] = top_k
        if record_tokens:
            generator.settings["record_tokens"] = True
        generator.set_sampling(temperature=temperature, top_p=top_p)
        return generator

    def set_sampling(self, *, temperature: float, top_p: float) -> None:
        self._temperature = temperature
        self._top_p = top_p
        self.settings = {**self.settings, "temperature": temperature, "top_p": top_p}

    def generate(self, prompt: str, *, task_id: str, attempt: int, seed: int) -> GenerationResult:
        del task_id, attempt
        return self.generate_batch(prompt, seed=seed, size=1)[0]

    def generate_batch(self, prompt: str, *, seed: int, size: int) -> list[GenerationResult]:
        torch = self._torch
        try:
            torch.manual_seed(seed)
            messages = [{"role": "user", "content": prompt}]
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._thinking,
            )
            inputs = self._tokenizer(rendered, return_tensors="pt").to(self._device)
            if size > 1:
                inputs = {key: value.expand(size, -1).contiguous() for key, value in inputs.items()}
            do_sample = self._temperature > 0
            kwargs: dict[str, object] = {
                "max_new_tokens": self._max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self._tokenizer.eos_token_id,
            }
            if do_sample:
                kwargs.update(temperature=self._temperature, top_p=self._top_p)
                if "top_k" in self.settings:
                    kwargs["top_k"] = self.settings["top_k"]
            if self._thinking_budget_tokens is not None:
                kwargs["logits_processor"] = [ThinkingBudget(
                    inputs["input_ids"].shape[1], self._thinking_budget_tokens, self._thinking_end_token(),
                )]
            with torch.inference_mode():
                output = self._model.generate(**inputs, **kwargs)
            eos = self._model.generation_config.eos_token_id
            eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
            responses = []
            input_tokens = inputs["input_ids"].shape[1]
            for index, tokens in enumerate(output[:, input_tokens:].tolist()):
                end = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), None)
                recorded = {}
                if self.settings.get("record_tokens"):
                    recorded = {
                        "sampled_token_ids": tuple(tokens[:end]),
                        "prompt_token_ids": tuple(inputs["input_ids"][index].tolist()),
                    }
                responses.append(replace(
                    self._decode(tokens[:end], seed, index, size),
                    input_tokens=input_tokens,
                    truncated=end is None and len(tokens) >= self._max_new_tokens,
                    **recorded,
                ))
            return responses
        except Exception as exc:
            return [GenerationResult(raw_output="", generation_error=f"{type(exc).__name__}: {exc}") for _ in range(size)]

    def _decode(self, tokens, seed, index, size):
        raw = self._tokenizer.decode(tokens, skip_special_tokens=not self._thinking)
        info = {"output_tokens": len(tokens), "batch_seed": seed if size > 1 else None,
                "batch_index": index if size > 1 else None}
        if not self._thinking:
            return GenerationResult(raw_output=raw, **info)
        end_token = self._thinking_end_token()
        final_tokens = final_answer_tokens(tokens, end_token)
        final = self._tokenizer.decode(final_tokens, skip_special_tokens=True) if final_tokens is not None else ""
        budget = self._thinking_budget_tokens
        forced = (budget is not None and len(tokens) > budget and tokens[budget] == end_token
                  and end_token not in tokens[:budget])
        return GenerationResult(raw_output=raw, final_output=final,
                                reasoning_complete=final_tokens is not None, reasoning_forced=forced, **info)

    def _thinking_end_token(self):
        token = self._tokenizer.convert_tokens_to_ids("</think>")
        if token is None or token == self._tokenizer.unk_token_id:
            raise ValueError("Thinking checkpoint lacks a dedicated </think> token")
        return token


class BatchedQwenGenerator:
    """Generate independent samples of one prompt with a recorded batch RNG seed."""

    def __init__(self, model: TransformersQwenGenerator, *, size: int, attempt_budget: int,
                 prompt_suffix: str = ""):
        self.model = model
        self.model_name = model.model_name
        self.settings = {**model.settings, "generation_batch_size": size,
                         "batch_rng_seed": "scheduled seed of the first attempt in each batch",
                         "prompt_suffix": prompt_suffix}
        self.size = size
        self.attempt_budget = attempt_budget
        self.prompt_suffix = prompt_suffix
        self.responses: list[GenerationResult] = []

    def generate(self, prompt: str, *, task_id: str, attempt: int, seed: int) -> GenerationResult:
        prompt += self.prompt_suffix
        index = (attempt - 1) % self.size
        if index == 0:
            count = min(self.size, self.attempt_budget - attempt + 1)
            self.responses = self.model.generate_batch(prompt, seed=seed, size=count)
        return replace(self.responses[index], prompt_used=prompt)

