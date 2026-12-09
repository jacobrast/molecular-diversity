"""Matched on-policy diversity training and fixed-budget RDKit search."""

from dataclasses import dataclass, field
from functools import lru_cache
import json
from math import isqrt
from pathlib import Path
from statistics import mean

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from molrl.rdkit_search import Node, descriptor_reward, feedback, qualifies, submitted_smiles
from molrl.string_curriculum_train import fingerprint
from molrl.tasks import MoleculeTask, PropertyConstraint

FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=8192)
def structural_signature(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol), FINGERPRINTS.GetFingerprint(mol)


def introduces_family(candidate, prior, threshold):
    core, fingerprint_bits = structural_signature(candidate)
    for smiles in prior:
        other_core, other_bits = structural_signature(smiles)
        if (core and core == other_core) or DataStructs.TanimotoSimilarity(fingerprint_bits, other_bits) >= threshold:
            return False
    return True


@dataclass
class Episode:
    task: MoleculeTask
    method: str
    root: Node = field(default_factory=lambda: Node(()))
    rows: list = field(default_factory=list)
    near_history: list = field(default_factory=list)
    hit_history: list = field(default_factory=list)
    tip: Node | None = None
    path: list = field(default_factory=list)
    expansion: Node | None = None
    expansion_reward: float = 0.0
    backups: int = 0

    def select_parent(self, horizon):
        if self.method == "full_rollout":
            if len(self.rows) % horizon == 0:
                self.tip = self.root
            return self.tip, "rollout"
        if self.expansion is not None:
            return self.expansion, "simulate"
        self.path = [self.root]
        while self.path[-1].expansion_draws >= 2 + isqrt(self.path[-1].visits):
            parent = self.path[-1]
            self.path.append(max(parent.children.values(), key=lambda child: child.ucb(parent.visits)))
        return self.path[-1], "expand"

    def prompt(self, parent):
        return (
            self.task.prompt() +
            "\nGive one connected molecule. Use the RDKit feedback to improve or try a different structure. "
            "Previously evaluated molecules on this branch: " +
            json.dumps(parent.history, separators=(",", ":")) + "\nNext SMILES:"
        )

    def record(self, parent, phase, response, settings, bonus):
        raw = response["raw"]
        submitted = submitted_smiles(raw) if not response["truncated"] else ""
        scored = feedback(self.task, submitted if "." not in submitted else "")
        reward = descriptor_reward(self.task, scored)
        hit = qualifies(scored)
        smiles = scored["smiles"]
        threshold = settings["family_similarity"]
        near = reward >= settings["diversity_proximity"]
        new_near = bool(near and introduces_family(smiles, self.near_history, threshold))
        if near and smiles not in self.near_history:
            self.near_history.append(smiles)
        new_hit_family = bool(hit and introduces_family(smiles, self.hit_history, threshold))
        if hit and smiles not in self.hit_history:
            self.hit_history.append(smiles)
        query = len(self.rows) + 1
        self.rows.append(dict(query=query, phase=phase, parent_path=parent.path, **response,
                              **scored, submitted_smiles=submitted, hit=hit, task_reward=reward,
                              new_near_family=new_near, new_hit_family=new_hit_family,
                              reward=reward + bonus * new_near))
        # Carry full scoring precision in the ledger and concise values in prompts.
        branch_feedback = dict(scored)
        branch_feedback["checks"] = {k: dict(v, value=round(v["value"], 3))
                                     for k, v in scored["checks"].items()}
        child = Node((*parent.history, branch_feedback), (*parent.path, query))
        if phase == "rollout":
            self.tip = child
        elif phase == "expand":
            parent.expansion_draws += 1
            self.path.append(parent.children.setdefault(smiles, child))
            self.expansion = child
            self.expansion_reward = reward
        else:
            value = max(self.expansion_reward, reward)
            for node in self.path:
                node.visits += 1
                node.return_sum += value
            self.backups += 1
            self.expansion = None

    def summary(self):
        first = next((r["query"] for r in self.rows if r["hit"]), None)
        return {
            "task": self.task.id, "method": self.method, "queries": len(self.rows),
            "hit_at": first, "unique_hits": len(self.hit_history),
            "hit_families": sum(r["new_hit_family"] for r in self.rows),
            "near_families": sum(r["new_near_family"] for r in self.rows),
            "valid": sum(r["valid"] for r in self.rows),
            "unique_valid": len({r["smiles"] for r in self.rows if r["valid"]}),
            "output_tokens": sum(len(r["response_ids"]) for r in self.rows),
            "backups": self.backups,
            "below_root_expansions": sum(r["phase"] == "expand" and bool(r["parent_path"]) for r in self.rows),
            "best_task_reward": max(r["task_reward"] for r in self.rows),
        }


def tasks_from_protocol(rows):
    return [MoleculeTask(row["id"], row["split"], row["description"],
                         tuple(PropertyConstraint(**c) for c in row["constraints"]))
            for row in rows]


class Policy:
    def __init__(self, model, tokenizer, settings):
        import torch
        from transformers import GenerationConfig

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.pad = tokenizer.pad_token_id
        eos = model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.generation = GenerationConfig(
            do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            max_new_tokens=settings["completion_cap"], pad_token_id=self.pad,
            eos_token_id=eos, use_cache=True,
        )

    def sample(self, prompts, seed, *, adapter_names=None):
        torch = self.torch
        torch.manual_seed(seed)
        rendered = [self.tokenizer.apply_chat_template([{"role": "user", "content": p}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        encoded = self.tokenizer(rendered, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        width = encoded.input_ids.shape[1]
        adapter_kwargs = {} if adapter_names is None else {"adapter_names": adapter_names}
        with torch.inference_mode():
            outputs = self.model.generate(**encoded, generation_config=self.generation,
                                          use_model_defaults=False, **adapter_kwargs)
        prompt_ids = encoded.input_ids.tolist()
        lengths = encoded.attention_mask.sum(dim=1).tolist()
        result = []
        for prompt, ids, length, tokens in zip(prompts, prompt_ids, lengths, outputs[:, width:].tolist(), strict=True):
            end = next((i + 1 for i, token in enumerate(tokens) if token in self.eos), None)
            result.append({"prompt": prompt, "prompt_ids": ids[-length:], "response_ids": tokens[:end],
                           "raw": self.tokenizer.decode(tokens[:end], skip_special_tokens=True),
                           "truncated": end is None, "batch_rng_seed": seed})
        return result

    def collect(self, task_list, repeats, method, seed, bonus=0.0, *, resume=None, after_step=None):
        settings = self.settings
        n = settings["generation_batch"]
        episodes = resume if resume is not None else [
            Episode(task, method) for task in task_list for _ in range(repeats)
        ]
        first_step = len(episodes[0].rows)
        for step in range(first_step, settings["queries"]):
            for batch, i in enumerate(range(0, len(episodes), n)):
                group = episodes[i:i+n]
                choices = [ep.select_parent(settings["horizon"]) for ep in group]
                prompts = [ep.prompt(parent) for ep, (parent, _) in zip(group, choices, strict=True)]
                responses = self.sample(prompts, seed + 100 * step + batch)
                for ep, (parent, phase), response in zip(group, choices, responses, strict=True):
                    ep.record(parent, phase, response, settings, bonus)
            if after_step is not None:
                after_step(step + 1, episodes)
        return episodes

    def update(self, episodes, optimizer, *, objective="shaped"):
        torch = self.torch
        queries = self.settings["queries"]
        n = len(episodes)
        if objective == "hit":
            samples = hit_credit(episodes, queries)
        elif objective == "shaped":
            # Leave-one-episode-out baseline at the same step, matching the
            # earlier curriculum's return-to-go credit without the PPO ratio.
            returns = []
            for episode in episodes:
                total = 0.0
                values = []
                for row in reversed(episode.rows):
                    total += row["reward"]
                    values.append(total)
                returns.append(list(reversed(values)))
            samples = []
            for ep, values in zip(episodes, returns, strict=True):
                for t, (row, value) in enumerate(zip(ep.rows, values, strict=True)):
                    baseline = (sum(x[t] for x in returns) - value) / (n - 1)
                    if value != baseline:
                        samples.append((row, (value - baseline) / queries))
        else:
            raise ValueError(f"Unknown objective {objective}")
        if not samples:
            return {"updated_actions": 0, "gradient_norm": 0.0}
        samples.sort(key=lambda item: len(item[0]["prompt_ids"]) + len(item[0]["response_ids"]))
        micro = self.settings["gradient_microbatch"]
        base = self.model.get_base_model()
        optimizer.zero_grad(set_to_none=True)
        self.model.train()
        for start in range(0, len(samples), micro):
            chunk = samples[start:start+micro]
            sequences = [row["prompt_ids"] + row["response_ids"] for row, _ in chunk]
            width = max(map(len, sequences))
            ids = torch.tensor([seq + [self.pad] * (width - len(seq)) for seq in sequences], device="cuda")
            attention = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in sequences], device="cuda")
            indices, positions, targets, weights = [], [], [], []
            for index, (row, advantage) in enumerate(chunk):
                response = row["response_ids"]
                p = len(row["prompt_ids"])
                indices.extend([index] * len(response))
                positions.extend(range(p - 1, p + len(response) - 1))
                targets.extend(response)
                weights.extend([advantage / (n * queries)] * len(response))
            hidden = base.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
            logits = base.lm_head(hidden[indices, positions]).float()
            losses = torch.nn.functional.cross_entropy(logits, torch.tensor(targets, device="cuda"), reduction="none")
            (losses * torch.tensor(weights, device="cuda")).sum().backward()
        params = [param for param in self.model.parameters() if param.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        return {"updated_actions": len(samples), "gradient_norm": float(norm)}


def hit_credit(episodes, queries):
    """REINFORCE credit for hitting at least once, with a same-task baseline."""
    grouped = {}
    for episode in episodes:
        first = next((r["query"] for r in episode.rows if r["hit"]), None)
        grouped.setdefault(episode.task.id, []).append((episode, first))
    samples = []
    for group in grouped.values():
        if len(group) < 2:
            raise ValueError("Each sampled task needs at least two episodes")
        successes = sum(first is not None for _, first in group)
        for episode, first in group:
            reward = int(first is not None)
            baseline = (successes - reward) / (len(group) - 1)
            if reward != baseline:
                # Once the first hit occurs, later actions cannot affect the reward.
                samples.extend((r, (reward - baseline) / queries) for r in episode.rows[:first])
    return samples


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_seed(protocol, label, arm, policy, output, publish, recovery=()):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = protocol["settings"]
    torch = policy.torch
    output.mkdir(parents=True, exist_ok=True)
    train = tasks_from_protocol(protocol["tasks"]["development"])
    held = tasks_from_protocol(protocol["tasks"]["held_out_evaluation"])
    initial = fingerprint(get_peft_model_state_dict(policy.model))
    if initial != protocol["initial_adapters"][label]["fingerprint"]:
        raise RuntimeError("Warm-start adapter differs from the archived reference")
    summary = {"seed": label, "arm": arm, "initial_fingerprint": initial,
               "gpu": torch.cuda.get_device_name(), "updates": [], "evaluation": {}}
    trace_path = output / "trace.jsonl"
    prior = []
    if trace_path.exists():
        if not recovery:
            raise RuntimeError(f"Refusing to overwrite an existing trace: {trace_path}")
        with trace_path.open() as handle:
            prior = [json.loads(line) for line in handle if line.endswith("\n")]
        trace_path.replace(output / "trace.interrupted.jsonl")
    saved = next((row for row in reversed(recovery) if row["stage"] == "saved_adapter"), None)
    with trace_path.open("x", buffering=1) as trace:
        def reuse(records):
            for row in records:
                trace.write(json.dumps(row, allow_nan=False) + "\n")
            return [{k: v for k, v in row.items() if k != "rows"} for row in records]

        def record(episodes, stage, method, **meta):
            rows = []
            for number, ep in enumerate(episodes, 1):
                row = {"stage": stage, "method": method, "episode": number, **meta, **ep.summary()}
                trace.write(json.dumps({**row, "rows": ep.rows}, allow_nan=False) + "\n")
                rows.append(row)
            return rows

        def evaluate(stage):
            for method in ("full_rollout", "mcts"):
                completed = [row for row in prior if row["stage"] == stage and row["method"] == method]
                if len(completed) == len(held) * cfg["evaluation_episodes_per_task"]:
                    rows = reuse(completed)
                else:
                    episodes = policy.collect(held, cfg["evaluation_episodes_per_task"], method,
                                              protocol["evaluation_seeds"][label])
                    rows = record(episodes, stage, method)
                summary["evaluation"][stage + "_" + method] = rows
                publish({"stage": stage, "seed": label, "method": method,
                         "hit": sum(row["hit_at"] is not None for row in rows), "episodes": len(rows),
                         "reused": len(completed) == len(rows)})

        if arm == "task_only":
            evaluate("warm_start")
        if saved:
            restored = [row for row in prior if row["stage"] == "train"]
            updates = [row for row in recovery if row["stage"] == "training"]
            if len(restored) != cfg["updates"] * cfg["training_episodes_per_update"] or len(updates) != cfg["updates"]:
                raise RuntimeError("Saved adapter lacks a full committed training trace")
            set_peft_model_state_dict(policy.model, load_file(output / "adapter" / "adapter_model.safetensors"))
            if fingerprint(get_peft_model_state_dict(policy.model)) != saved["fingerprint"]:
                raise RuntimeError("Recovered adapter differs from the saved fingerprint")
            reuse(restored)
            summary["updates"] = [{k: v for k, v in row.items() if k != "arm"} for row in updates]
        else:
            params = [p for p in policy.model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=0.0)
            bonus = cfg["diversity_weight"] if arm == "diversity" else 0.0
            for i in range(cfg["updates"]):
                target = train[i % len(train)]
                episodes = policy.collect([target], cfg["training_episodes_per_update"], "full_rollout",
                                          protocol["training_seeds"][label] + i * 10000, bonus)
                rows = record(episodes, "train", "full_rollout", update=i + 1)
                update = policy.update(episodes, optimizer)
                entry = {"stage": "training", "seed": label, "update": i + 1, "task": target.id,
                         "output_tokens": sum(r["output_tokens"] for r in rows),
                         "hits": sum(r["hit_at"] is not None for r in rows),
                         "mean_near_families": mean(r["near_families"] for r in rows), **update}
                summary["updates"].append(entry)
                publish(entry)
            policy.model.save_pretrained(output / "adapter", safe_serialization=True)
        summary["final_fingerprint"] = fingerprint(get_peft_model_state_dict(policy.model))
        publish({"stage": "saved_adapter", "seed": label, "fingerprint": summary["final_fingerprint"]})
        evaluate("trained")
    write_json(output / "summary.json", summary)
    publish({"stage": "completed", "seed": label})
    return summary
