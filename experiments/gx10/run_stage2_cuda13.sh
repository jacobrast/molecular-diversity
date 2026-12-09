#!/usr/bin/env bash
set -euo pipefail

inputs=/home/jrast/gx10-qwen4b-benchmark-20261124
output=${GX10_OUTPUT_DIR:?Submit through gx10-job}
cd "$output"
mkdir -p .cache
export PYTHONPATH="$inputs/cot-src"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$output/.cache"
export HF_HOME="$output/.cache/huggingface"
export HF_HUB_OFFLINE=1

runtime=/srv/gx10-results/b64539f0aa494881b2d81cdcb9c32a66
validation=/srv/gx10-results/0106fd6bcffb44abb50b5a8fbe750c3d
python="$runtime/cuda13/bin/python"
test -x "$python"
test -r "$validation/validation.json"
"$python" -m pip freeze > "$output/runtime-requirements.txt"
test -r "$inputs/thinking-model-ready"
test -r "$inputs/model-thinking/model.safetensors.index.json"
test -r "$inputs/cot-inputs/protocol.json"
test -r "$inputs/cot-src/molrl/novelty_decoding.py"

exec "$python" -u - "$inputs" "$output" <<'PY'
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import partial
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

import torch
from transformers import AutoTokenizer

from molrl.novelty_decoding import SeenThinkingAnswerPrefixBlock
from molrl.string_curriculum_train import run
from molrl.task_aware_curriculum import TaskAwareAPI, schedule
from molrl.trace_validity import TAG_PROMPTS, score_trace_feedback

inputs, output = map(Path, sys.argv[1:])
model_path = inputs / "model-thinking"
archive = json.loads((inputs / "cot-inputs/protocol.json").read_text())
model = "Qwen/Qwen3-4B-Thinking-2507"
revision = "768f209d9ea81521153ed38c47d515654e938aea"
deadline = (datetime.now(timezone.utc) + timedelta(days=12)).isoformat()
train_tasks = [task["id"] for task in archive["tasks"] if task["split"] == "development"]
test_tasks = [task["id"] for task in archive["tasks"] if task["split"] == "held_out_evaluation"]
assert len(train_tasks) == len(test_tasks) == 3
assert torch.cuda.is_available(), "The GX10 queue worker cannot see CUDA"
template = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
assert template.apply_chat_template(
    [{"role": "user", "content": "Test"}], tokenize=False, add_generation_prompt=True
).endswith("<think>\n")
del template
started = monotonic()
print(f"Stage 2: {torch.cuda.get_device_name()} / PyTorch {torch.__version__}", flush=True)


class ThinkingTasks(TaskAwareAPI):
    def prompt(self, stage, history, evaluation=False):
        prefix = TAG_PROMPTS[self.protocol["candidate_prompt"]] if "candidate_prompt" in self.protocol else ""
        return prefix + super().prompt(stage, history, evaluation)

    def evaluation_spec(self, stage):
        return dict(super().evaluation_spec(stage), episodes_per_history_condition=8)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def jobs(condition, tasks):
    return [{"name": f"{condition}__{task}", "stage": f"qual_{task}"} for task in tasks]


def phase(name, stage, updates, evaluations, checkpoints, training_stages=None,
          adapter_path=None, save_optimizer_checkpoints=False):
    result = dict(
        name=name, stage=stage, updates=updates, reset=True,
        checkpoints=checkpoints, evaluation_plan=evaluations,
        save_optimizer_checkpoints=save_optimizer_checkpoints,
    )
    if training_stages is not None:
        result["training_stages"] = training_stages
    if adapter_path is not None:
        result.update(adapter_path=str(adapter_path), adapter_file_sha256=sha256(
            (adapter_path / "adapter_model.safetensors").read_bytes()).hexdigest())
    return result


def protocol(name, seed, phase_config, *, cap=64, answer_only=False, marked=False, baselines=()):
    settings = dict(archive["settings"], device="cuda", max_new_tokens=cap,
                    training_answer_only_ppo=answer_only)
    for key in ("training_thinking_tag_at", "evaluation_thinking_tag_at"):
        if marked:
            settings[key] = 400
        else:
            settings.pop(key, None)
    result = dict(
        run_name=name, model=model, revision=revision, deadline_utc=deadline,
        seed=seed, initialization_seed=archive["initialization_seed"],
        evaluation_seed=archive["evaluation_seed"], settings=settings,
        tasks=archive["tasks"], prompt_variant=archive["prompt_variant"],
        baseline_evaluations=list(baselines), phases=[phase_config],
    )
    if marked:
        result["candidate_prompt"] = "delayed_tag"
    return result


def train(name, config, new_updates, *, task_aware=True, repeat_block=False, fork=None,
          weights=None, shared_rollout=None):
    destination = output / name
    destination.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    if weights is not None:
        config["trace_weights"] = dict(validity=weights[0], diversity=weights[1])
    if fork is not None:
        source, previous_updates = fork
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        assert len(checkpoint["updates"]) == previous_updates and checkpoint["optimizer"]["state"]
        checkpoint["protocol"] = config
        torch.save(checkpoint, destination / "answer_ppo_latest.pt")
        del checkpoint
    write_json(destination / "protocol.json", config)
    print(f"Starting {name}: {new_updates} new PPO updates", flush=True)

    def publish(event):
        counts[event["kind"]] += 1
        with (destination / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    feedback = partial(score_trace_feedback, validity_weight=weights[0], diversity_weight=weights[1]) if weights else None
    summary = run(
        config, model_path, destination, publish, ThinkingTasks(config) if task_aware else None,
        evaluation_thinking_logits_processor=SeenThinkingAnswerPrefixBlock if repeat_block else None,
        training_trace_feedback=feedback, shared_rollout=shared_rollout,
    )
    if summary["status"] != "complete" or counts["update"] != new_updates:
        raise RuntimeError(f"{name} incomplete: {summary['status']}, {counts['update']}/{new_updates} new updates")
    gc.collect()
    torch.cuda.empty_cache()
    return destination


warmup_phase = phase("direct_smiles", "smiles", 8, {}, [8])
warmup = train("warmup", protocol("warmup", 8041100, warmup_phase, cap=32), 8, task_aware=False)
warmup_adapter = warmup / "adapters/direct_smiles/update-08"
curriculum_phase = phase(
    "staged", "qualified", 18,
    {"0": jobs("after_warmup", train_tasks), "6": jobs("after_6", train_tasks),
     "12": jobs("after_12", train_tasks), "18": jobs("after_ppo", train_tasks + test_tasks)},
    [6, 12, 18], schedule(train_tasks, True), warmup_adapter,
)
curriculum = train(
    "curriculum",
    protocol("curriculum", 8081100, curriculum_phase, baselines=jobs("before_ppo", train_tasks + test_tasks)),
    18,
)
curriculum_adapter = curriculum / "adapters/staged/update-18"
task_cycle = [f"qual_{task}" for task in train_tasks]
answer_seed = 8099100
answer_phase = phase(
    "answer_ppo", "qualified", 9,
    {str(n): jobs(f"answer_ppo_update_{n:02d}", train_tasks) for n in (3, 6, 9)},
    [3, 6, 9], task_cycle * 3, curriculum_adapter,
)
answer = train(
    "answer_only", protocol("answer_only", answer_seed, answer_phase, answer_only=True),
    9, repeat_block=True,
)
answer_checkpoint = answer / "answer_ppo_latest.pt"
answer_adapter = answer / "adapters/answer_ppo/update-09"


def trace_arm(group, arm, seed, initial, end, checkpoints, weights):
    name = f"{group}/{arm}"
    config = protocol(
        name, seed,
        phase("answer_ppo", "qualified", end,
              {str(n): jobs(f"trace_update_{n:02d}", train_tasks) for n in checkpoints},
              checkpoints, task_cycle * (end // 3), curriculum_adapter, True),
        answer_only=True, marked=True,
    )
    return train(
        name, config, end - initial[1], fork=initial, weights=weights, repeat_block=True,
        shared_rollout=(initial[1] + 1, output / group / "shared_first_rollout.json"),
    )


for arm, weights in (("answer_only", (0.0, 0.0)), ("trace_validity", (0.25, 0.0))):
    trace_arm("validity", arm, answer_seed, (answer_checkpoint, 9), 18, [12, 15, 18], weights)
validity_checkpoint = output / "validity/trace_validity/training_checkpoints/answer_ppo-18.pt"
validity, diversity = [
    trace_arm("diversity", arm, 8299100, (validity_checkpoint, 18), 24, [21, 24], weights)
    for arm, weights in (("trace_validity", (0.25, 0.0)), ("validity_plus_diversity", (0.25, 0.25)))
]


def evaluate(name, adapter, tasks, *, marked=False):
    evaluation_phase = phase("evaluation", "qualified", 0, {"0": jobs(name, tasks)}, [], adapter_path=adapter)
    return train(
        f"assessment/{name}",
        protocol(name, answer_seed, evaluation_phase, marked=marked), 0, repeat_block=True,
    )


answer_test = evaluate("answer09_original", answer_adapter, test_tasks)
validity_adapter = validity / "adapters/answer_ppo/update-21"
diversity_adapter = diversity / "adapters/answer_ppo/update-21"
validity_test = evaluate("validity21_marked", validity_adapter, test_tasks, marked=True)
evaluate("validity21_original", validity_adapter, train_tasks)
diversity_eval = evaluate("diversity21_original", diversity_adapter, train_tasks + test_tasks)


def mean_score(root, condition, tasks):
    episodes = []
    for task in tasks:
        file = root / "evaluation" / f"{condition}__{task}" / "empty.json"
        episodes.extend(json.loads(file.read_text()))
    assert len(episodes) == 24 and all(len(episode["rows"]) == 20 for episode in episodes)
    return mean(episode["new_qualifying_molecules"] for episode in episodes)


rows = [
    dict(policy="answer-only PPO 9", format="original",
         development=mean_score(answer, "answer_ppo_update_09", train_tasks),
         historical_held_out=mean_score(answer_test, "answer09_original", test_tasks)),
    dict(policy="trace-validity PPO 21", format="token-400 marker",
         development=mean_score(validity, "trace_update_21", train_tasks),
         historical_held_out=mean_score(validity_test, "validity21_marked", test_tasks)),
    dict(policy="validity then diversity PPO 21", format="original",
         development=mean_score(diversity_eval, "diversity21_original", train_tasks),
         historical_held_out=mean_score(diversity_eval, "diversity21_original", test_tasks)),
]
summary = dict(
    status="complete", model=model, revision=revision, updates=65,
    thinking_token_cap=512, evaluation=rows, wall_seconds=monotonic() - started,
)
write_json(output / "summary.json", summary)
print(json.dumps(summary, indent=2), flush=True)
PY
