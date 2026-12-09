"""Compare local LoRA REINFORCE with MCTS and sequential molecule rollouts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from molrl.generation import TransformersQwenGenerator
from molrl.rdkit_search import run_episode
from molrl.tasks import load_tasks


MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def policy_gradient(policy, optimizer, params, episodes, device, temperature):
    import torch
    from torch.nn.functional import cross_entropy

    returns = [summary["best_descriptor_reward"] for summary, _ in episodes]
    advantages = [r - (sum(returns) - r) / (len(returns) - 1) for r in returns]
    optimizer.zero_grad(set_to_none=True)
    used = 0
    for advantage, (_, actions) in zip(advantages, episodes, strict=True):
        if advantage == 0:
            continue
        for row in actions:
            prompt = row["prompt_token_ids"]
            sampled = row["sampled_token_ids"]
            # Include every fresh draw in the likelihood, even a failed SMILES
            # or a rollout that did not add a node. Tree selection is deterministic
            # conditional on those draws and adds no stochastic policy factor.
            ids = torch.tensor([prompt + sampled], device=device)
            target = ids[0, -len(sampled):]
            logits = policy(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(sampled)).logits[0]
            loss = cross_entropy(logits.float() / temperature, target, reduction="sum")
            loss = loss * (advantage / len(episodes))
            loss.backward()
            used += 1
    if used:
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
    else:
        norm = 0.0
    optimizer.zero_grad(set_to_none=True)
    return {"returns": returns, "advantages": advantages, "updated_actions": used, "gradient_norm": float(norm)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("configs/tasks_mcts_rdkit.yaml"))
    parser.add_argument("--task", default="mcts_mw_logp_tpsa")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--mps-limit-gib", type=float, default=2.5)
    parser.add_argument("--cap", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-episodes", type=int, default=2)
    parser.add_argument("--eval-pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=81174000)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    if min(args.cap, args.max_new_tokens, args.steps, args.eval_pairs) < 1 or args.batch_episodes < 2:
        parser.error("Require positive budgets and at least two training episodes per update")
    if min(args.lr, args.mps_limit_gib, args.temperature) <= 0:
        parser.error("Learning rate, MPS memory limit and sampling temperature must be positive")
    _, tasks = load_tasks(args.tasks)
    task = next((item for item in tasks if item.id == args.task), None)
    if task is None:
        parser.error(f"Unknown task {args.task}")
    if args.output.exists():
        parser.error("Output directory already exists")

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from rdkit import rdBase
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4 if args.device == "cpu" else 2)
    torch.manual_seed(args.seed)
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            parser.error("MPS is unavailable")
        torch.mps.set_per_process_memory_fraction(min(1.0, args.mps_limit_gib * 2**30 / torch.mps.recommended_max_memory()))

    run_started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    dtype = torch.bfloat16 if args.device == "mps" else torch.float32
    attention = "eager" if args.device == "mps" else "sdpa"
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=dtype, device_map={"": args.device},
        attn_implementation=attention,
    )
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0, target_modules=["q_proj", "v_proj"])
    policy = get_peft_model(base, lora).eval()
    if base.config.attention_dropout != 0:
        raise ValueError("Sampling and gradient recomputation require identical dropout-free policies")
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in policy.parameters() if p.requires_grad]
    initial = {name: tensor.detach().clone() for name, tensor in get_peft_model_state_dict(policy).items()}
    generator = TransformersQwenGenerator.from_loaded(
        policy, tokenizer, model_name=MODEL, revision=REVISION, temperature=args.temperature, top_p=1.0, top_k=0,
        max_new_tokens=args.max_new_tokens, record_tokens=True,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    train_count = args.steps * args.batch_episodes
    eval_seed = args.seed + (train_count + 1) * args.cap
    manifest = {
        **vars(args), "tasks": str(args.tasks), "output": str(args.output),
        "task_definition": asdict(task), "model": MODEL, "revision": REVISION, "generation": generator.settings,
        "eval_seed": eval_seed, "starting_smiles": None, "trainable_parameters": sum(p.numel() for p in params),
        "task_file_sha256": sha256(args.tasks.read_bytes()).hexdigest(),
        "gradient_checkpointing": True,
        "attention_implementation": attention,
        "training_reward": "Maximum descriptor reward observed during the episode",
        "miss_reward": "Zero for invalid, otherwise 0.8 / (1 + summed range-width-normalized violations)",
        "evaluation_success": "At least one proposal satisfies all exact RDKit bounds",
        "collectors": {"chain": "Sequential history", "mcts": "UCT with binary backups and one-step rollouts",
                       "greedy": "Same branching as UCT, select children by immediate descriptor reward"},
        "torch": str(torch.__version__), "transformers": transformers.__version__, "rdkit": rdBase.rdkitVersion,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summaries = []
    updates = []
    peak_mps = 0

    with (args.output / "trace.jsonl").open("x", buffering=1) as trace:
        def emit(event: dict) -> None:
            trace.write(json.dumps(event, allow_nan=False) + "\n")

        def collect(arm: str, stage: str, seed: int) -> tuple[dict, list[dict]]:
            nonlocal peak_mps
            actions = []

            def record(event: dict) -> None:
                if event["event"] == "proposal":
                    if event["generation_error"] is not None or not event["sampled_token_ids"]:
                        raise RuntimeError(f"Action failed at attempt {event['attempt']}: {event['generation_error']}")
                    actions.append(event)
                emit({"stage": stage, **event})

            summary = run_episode(generator, task, arm=arm, episode_seed=seed, cap=args.cap, on_event=record)
            if args.device == "mps":
                peak_mps = max(peak_mps, torch.mps.driver_allocated_memory())
            summary = {"stage": stage, **summary}
            summaries.append(summary)
            emit({"event": "summary", **summary})
            print(f"{stage} {arm} seed={seed} hit={summary['hit']} proposals={summary['attempts']} "
                  f"best={summary['best_descriptor_reward']:.3f} seconds={summary['seconds']:.1f}", flush=True)
            return summary, actions

        for arm in ("chain", "mcts"):
            set_peft_model_state_dict(policy, initial)
            optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
            for step in range(args.steps):
                episodes = [collect(arm, "train", args.seed + (step * args.batch_episodes + i) * args.cap)
                            for i in range(args.batch_episodes)]
                if args.device == "mps":
                    torch.mps.empty_cache()
                policy.train()
                update = policy_gradient(policy, optimizer, params, episodes, args.device, args.temperature)
                policy.eval()
                if args.device == "mps":
                    peak_mps = max(peak_mps, torch.mps.driver_allocated_memory())
                update = {"event": "update", "arm": arm, "step": step + 1, **update}
                updates.append(update)
                emit(update)
                print(json.dumps(update), flush=True)
            policy.save_pretrained(args.output / f"{arm}_adapter", save_embedding_layers=False)
            for pair in range(args.eval_pairs):
                collect(arm, "post_rl", eval_seed + pair * args.cap)
            del optimizer

        set_peft_model_state_dict(policy, initial)
        arms = ("chain", "mcts", "greedy")
        for pair in range(args.eval_pairs):
            for arm in arms[pair % len(arms):] + arms[:pair % len(arms)]:
                collect(arm, "frozen", eval_seed + pair * args.cap)

    result = {"episodes": summaries, "updates": updates, "seconds": round(perf_counter() - run_started, 3),
              "max_observed_mps_driver_gib": round(peak_mps / 2**30, 3) if args.device == "mps" else None}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
