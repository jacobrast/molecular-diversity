"""Small token-level PPO integration run for the pinned Qwen3 policy."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import comb
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from molrl.chem import evaluate_smiles
from molrl.diversity_decode import (
    attempt_history_entry,
    measured_constraint_misses,
    with_concise_scaffold_history,
    with_measured_misses,
    with_ring_request,
    with_scored_attempt_history,
)
from molrl.generation import extract_smiles
from molrl.tasks import load_tasks
from molrl.policy_math import normalization_parts


ROLLOUT_CHUNK_SIZE = 8


@dataclass(frozen=True)
class PPOConfig:
    updates: int = 4
    samples_per_prompt: int = 8
    max_new_tokens: int = 64
    microbatch: int = 2
    epochs: int = 2
    seed: int = 7032026
    learning_rate: float = 1e-5
    lora_rank: int = 8
    kl_coefficient: float = 0.05
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    gae_lambda: float = 0.95


def scaffold_credit_key(item, *, any_valid_scaffold=False):
    """Reward eligibility can ignore task bounds; invalid and empty cores never qualify."""
    if any_valid_scaffold:
        return item.scaffold_smiles if item.valid and item.scaffold_smiles else None
    return item.qualifying_scaffold


def terminal_rewards(scored, *, additional_only=False, frequency_exponent=0.0, marginal_budget=0,
                     any_valid_scaffold=False):
    """Assign scaffold credit once per prompt batch in sampled order."""
    if frequency_exponent or marginal_budget:
        keys = [scaffold_credit_key(item, any_valid_scaffold=any_valid_scaffold) for item in scored]
        frequencies = Counter(key for key in keys if key)
        if marginal_budget and frequencies:
            size = len(scored)
            others = min(marginal_budget, size) - 1
            # Conditional on this rollout being sampled, its scaffold is
            # unique only when the other draws exclude all matching rollouts.
            weight = {key: comb(size - count, others) / comb(size - 1, others)
                      for key, count in frequencies.items()}
        else:
            weight = {key: count ** -frequency_exponent for key, count in frequencies.items()}
        return [item.task_reward for item in scored], [
            weight.get(key, 0.0) for key in keys
        ]
    seen = set()
    bonuses = []
    for item in scored:
        scaffold = scaffold_credit_key(item, any_valid_scaffold=any_valid_scaffold)
        bonus = int(bool(scaffold) and scaffold not in seen and (bool(seen) or not additional_only))
        bonuses.append(bonus)
        if scaffold:
            seen.add(scaffold)
    return [item.task_reward for item in scored], bonuses


def weighted_terminal_rewards(base_rewards, bonuses, task_weight, scaffold_weight):
    return [
        task_weight * base + scaffold_weight * bonus
        for base, bonus in zip(base_rewards, bonuses, strict=True)
    ]


def prompt_scaffold_bonus(scaffold, shown_scaffolds):
    """Reward a qualifying core only if it was absent before generation."""
    return int(bool(scaffold) and scaffold not in shown_scaffolds)


def molecular_novelty_rewards(scored):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    prior = []
    rewards = []
    for item in scored:
        if not item.constraints_satisfied or not item.canonical_smiles:
            rewards.append(0.0)
            continue
        fingerprint = generator.GetFingerprint(Chem.MolFromSmiles(item.canonical_smiles))
        similarity = max(DataStructs.BulkTanimotoSimilarity(fingerprint, prior), default=0.0)
        rewards.append(1.0 - similarity)
        prior.append(fingerprint)
    return rewards


def episode_returns(parts):
    """Undiscounted token returns across the ordered responses to one task."""
    suffix = 0.0
    completed = []
    for rewards, mask in reversed(parts):
        masked_rewards = rewards * mask
        completed.append((masked_rewards.flip(-1).cumsum(-1).flip(-1) + suffix) * mask)
        suffix = suffix + masked_rewards.sum()
    return list(reversed(completed))


def advantages_and_returns(rewards, values, mask, gae_lambda):
    advantages = torch.zeros_like(values)
    carry = torch.zeros_like(values[:, 0])
    next_value = torch.zeros_like(carry)
    for index in reversed(range(values.shape[1])):
        active = mask[:, index]
        delta = rewards[:, index] + next_value - values[:, index]
        carry = (delta + gae_lambda * carry) * active
        advantages[:, index] = carry
        next_value = values[:, index] * active
    return advantages, (advantages + values) * mask


def episode_advantages_and_returns(parts, gae_lambda):
    """Continue token GAE across responses, keeping batch episodes separate."""
    carry = torch.zeros_like(parts[0][1][:, 0])
    next_value = torch.zeros_like(carry)
    completed = []
    for rewards, values, mask in reversed(parts):
        advantages = torch.zeros_like(values)
        for index in reversed(range(values.shape[1])):
            active = mask[:, index]
            delta = rewards[:, index] + next_value - values[:, index]
            carry = torch.where(active, delta + gae_lambda * carry, carry)
            advantages[:, index] = carry * active
            next_value = torch.where(active, values[:, index], next_value)
        completed.append((advantages, (advantages + values) * mask))
    return list(reversed(completed))


def response_mask(tokens, eos_ids):
    eos = torch.isin(tokens, eos_ids)
    # Include the first EOS action and exclude every token after it.
    return (eos.cumsum(dim=1) - eos.long()) == 0


def token_stats(policy, value_head, sequences, prompt_length, attention_mask):
    # Qwen3's decoder layers contain the PEFT adapters. Project only the
    # states that predict response tokens, including the final prompt state.
    causal_lm = policy.get_base_model()
    hidden = causal_lm.model(
        input_ids=sequences, attention_mask=attention_mask,
        position_ids=(attention_mask.long().cumsum(-1) - 1).masked_fill(attention_mask == 0, 1),
        use_cache=False,
    ).last_hidden_state[:, prompt_length - 1 : -1]
    logits = causal_lm.lm_head(hidden).float()
    labels = sequences[:, prompt_length:]
    logprobs = -F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).reshape_as(labels)
    values = value_head(hidden.float()).squeeze(-1) if value_head is not None else None
    return logprobs, values


def collect_latest_miss_rollouts(policy, value_head, tokenizer, tasks, config, episodes,
                                *, cross_attempt_gae=False):
    from transformers import GenerationConfig

    eos_ids = policy.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
    eos = torch.tensor(eos_ids, device="cuda")
    generation = GenerationConfig(
        max_new_tokens=config.max_new_tokens, do_sample=True, temperature=1.0,
        top_p=1.0, top_k=0, eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
    )
    groups = []
    counts = {"valid": 0, "on_spec": 0, "scaffold_bonus_events": 0, "scaffold_bonus_mass": 0,
              "response_tokens": 0, "generation_seconds": 0.0, "prompt_batches": {}}
    for task in tasks:
        base = with_ring_request(task.prompt())
        seen = [{} for _ in range(episodes)]
        molecules = [set() for _ in range(episodes)]
        misses = [""] * episodes
        episode_parts = []
        for _ in range(config.samples_per_prompt):
            prompts = [with_concise_scaffold_history(base, cores) if cores
                       else with_measured_misses(base, miss, corrective=True)
                       for cores, miss in zip(seen, misses, strict=True)]
            rendered = [tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            ) for prompt in prompts]
            inputs = tokenizer(rendered, padding=True, padding_side="left", return_tensors="pt",
                               add_special_tokens=False).to("cuda")
            prompt_length = inputs.input_ids.shape[1]
            started = perf_counter()
            sequences = policy.generate(**inputs, generation_config=generation, use_model_defaults=False)
            torch.cuda.synchronize()
            counts["generation_seconds"] += perf_counter() - started
            responses = sequences[:, prompt_length:]
            mask = response_mask(responses, eos)
            attention = torch.cat((inputs.attention_mask, mask.long()), dim=1)
            terminal = []
            for i, raw in enumerate(tokenizer.batch_decode(responses, skip_special_tokens=True)):
                item = evaluate_smiles(extract_smiles(raw), task)
                bonus = prompt_scaffold_bonus(item.qualifying_scaffold, seen[i])
                terminal.append(bonus)
                counts["valid"] += item.valid
                counts["on_spec"] += item.constraints_satisfied
                if item.constraints_satisfied:
                    molecules[i].add(item.canonical_smiles)
                if item.qualifying_scaffold:
                    seen[i][item.qualifying_scaffold] = None
                misses[i] = "" if seen[i] else measured_constraint_misses(task, item)
            counts["scaffold_bonus_events"] += sum(terminal)
            counts["scaffold_bonus_mass"] += sum(terminal)
            lengths = mask.sum(dim=1)
            counts["response_tokens"] += lengths.sum().item()
            old_logprobs, old_values = token_stats(policy, value_head, sequences, prompt_length, attention)
            with policy.disable_adapter():
                reference_logprobs, _ = token_stats(policy, None, sequences, prompt_length, attention)
            kl = (old_logprobs - reference_logprobs) * mask
            rewards = -config.kl_coefficient * kl
            terminal_tensor = torch.tensor(terminal, device="cuda", dtype=rewards.dtype)
            rewards.scatter_add_(1, (lengths - 1).unsqueeze(1), terminal_tensor.unsqueeze(1))
            if cross_attempt_gae:
                episode_parts.append((sequences, prompt_length, attention, mask, old_logprobs, old_values, rewards, kl))
            else:
                advantages, returns = advantages_and_returns(rewards, old_values, mask, config.gae_lambda)
                groups.append((sequences, prompt_length, attention, mask, old_logprobs, advantages, returns, kl))
        if cross_attempt_gae:
            estimates = episode_advantages_and_returns(
                [(part[6], part[5], part[3]) for part in episode_parts], config.gae_lambda
            )
            for part, (advantages, returns) in zip(episode_parts, estimates, strict=True):
                sequences, length, attention, mask, logprobs, _, _, kl = part
                groups.append((sequences, length, attention, mask, logprobs, advantages, returns, kl))
        counts["prompt_batches"][task.id] = {
            "independent_episodes": episodes,
            "samples": episodes * config.samples_per_prompt,
            "distinct_qualifying_scaffolds_by_episode": [len(cores) for cores in seen],
            "distinct_qualifying_molecules_by_episode": [len(items) for items in molecules],
        }
    return groups, counts


def collect_rollouts(policy, value_head, tokenizer, tasks, config, task_weight, bonus_weight,
                     *, additional_only=False, frequency_exponent=0.0, marginal_budget=0,
                     condition_on_scaffolds=False, full_scaffold_history=False,
                     molecule_novelty=False, episode_credit=False, scored_attempt_history=False,
                     any_valid_scaffold=False, capture_rollouts=False, history_any_valid_scaffolds=False):
    from transformers import GenerationConfig

    groups = []
    valid = on_spec = bonus_events = tokens = 0
    bonus_mass = 0.0
    prompt_batches = {}
    generation_seconds = 0.0
    rollout_records = []
    trace = sha256()
    eos_ids = policy.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
    eos_tensor = torch.tensor(eos_ids, device="cuda")
    generation_config = GenerationConfig(
        max_new_tokens=config.max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )
    for task in tasks:
        base_prompt = with_ring_request(task.prompt()) if condition_on_scaffolds else task.prompt()
        chunk_limit = 1 if condition_on_scaffolds else ROLLOUT_CHUNK_SIZE
        chunks = []
        scored = []
        prompt_bonuses = []
        seen = {}
        history = []
        task_records = []
        cached_prompt, input_ids = None, None
        for start in range(0, config.samples_per_prompt, chunk_limit):
            shown_scaffolds = list(seen) if full_scaffold_history else list(seen)[-2:]
            prompt = with_scored_attempt_history(base_prompt, history) if scored_attempt_history else base_prompt
            if condition_on_scaffolds:
                prompt = with_concise_scaffold_history(prompt, shown_scaffolds)
            if prompt != cached_prompt:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False,
                )
                input_ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
                cached_prompt = prompt
            prompt_length = input_ids.shape[1]
            chunk_size = min(chunk_limit, config.samples_per_prompt - start)
            inputs = input_ids.expand(chunk_size, -1).contiguous()
            started = perf_counter()
            sequences = policy.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                generation_config=generation_config,
                use_model_defaults=False,
            )
            torch.cuda.synchronize()
            generation_seconds += perf_counter() - started
            responses = sequences[:, prompt_length:]
            mask = response_mask(responses, eos_tensor)
            attention = torch.cat((torch.ones_like(inputs), mask.long()), dim=1)
            output_strings = tokenizer.batch_decode(responses, skip_special_tokens=True)
            for raw in output_strings:
                item = evaluate_smiles(extract_smiles(raw), task)
                scored.append(item)
                if capture_rollouts:
                    trace.update(repr((task.id, len(scored), prompt, raw)).encode())
                    task_records.append({"task_id": task.id, "attempt": len(scored),
                                         "generation_prompt": prompt, "raw_output": raw,
                                         "extracted_smiles": extract_smiles(raw), **item.to_dict()})
                if scored_attempt_history:
                    history.append(attempt_history_entry(len(scored), raw, item))
                if full_scaffold_history:
                    prompt_bonuses.append(prompt_scaffold_bonus(item.qualifying_scaffold, shown_scaffolds))
                history_key = scaffold_credit_key(item, any_valid_scaffold=history_any_valid_scaffolds)
                if condition_on_scaffolds and history_key:
                    seen[history_key] = None
            lengths = mask.sum(dim=1)
            tokens += lengths.sum().item()
            chunks.append((start, prompt_length, sequences, mask, attention, lengths))

        # Credit is assigned across the full prompt batch, including repeats
        # that span different GPU generation chunks.
        base_reward, bonuses = terminal_rewards(
            scored, additional_only=additional_only, frequency_exponent=frequency_exponent,
            marginal_budget=marginal_budget,
            any_valid_scaffold=any_valid_scaffold,
        )
        if full_scaffold_history and not any_valid_scaffold:
            bonuses = prompt_bonuses
        if molecule_novelty:
            bonuses = molecular_novelty_rewards(scored)
        terminal_rewards_for_prompt = weighted_terminal_rewards(
            base_reward, bonuses, task_weight, bonus_weight
        )
        if capture_rollouts:
            for record, bonus, reward in zip(task_records, bonuses, terminal_rewards_for_prompt, strict=True):
                record.update(scaffold_bonus=bonus, combined_terminal_reward=reward)
            rollout_records.extend(task_records)
        if episode_credit:
            # The existing evaluator's distinct qualifying scaffold count is
            # the sum of first-seen events. Emit that score at episode end.
            terminal_rewards_for_prompt = [0.0] * (len(scored) - 1) + [sum(terminal_rewards_for_prompt)]
        valid += sum(item.valid for item in scored)
        on_spec += sum(int(reward) for reward in base_reward)
        positive_events = sum(bonus > 0 for bonus in bonuses)
        bonus_events += positive_events
        bonus_mass += sum(bonuses)
        distinct = len({item.qualifying_scaffold for item in scored if item.qualifying_scaffold})
        prompt_batches[task.id] = {
            "samples": len(scored),
            "valid": sum(item.valid for item in scored),
            "on_spec": sum(base_reward),
            "distinct_qualifying_scaffolds": distinct,
            "distinct_valid_scaffolds": len({item.scaffold_smiles for item in scored if item.valid and item.scaffold_smiles}),
            "distinct_valid_molecules": len({item.canonical_smiles for item in scored if item.valid}),
            "distinct_qualifying_molecules": len({item.canonical_smiles for item in scored if item.constraints_satisfied}),
            "positive_scaffold_bonus_events": positive_events,
            "repeated_qualifying_scaffolds": sum(
                bool(item.qualifying_scaffold) for item in scored
            ) - distinct,
        }
        if len(chunks) > 1:
            print(f"{task.id}: {distinct} distinct qualifying scaffolds "
                  f"across {len(scored)} attempts", flush=True)

        episode_parts = []
        for start, prompt_length, sequences, mask, attention, lengths in chunks:
            for offset in range(0, len(sequences), config.microbatch):
                end = min(offset + config.microbatch, len(sequences))
                ids = sequences[offset:end]
                attn = attention[offset:end]
                active = mask[offset:end]
                old_logprobs, old_values = token_stats(policy, value_head, ids, prompt_length, attn)
                with policy.disable_adapter():
                    reference_logprobs, _ = token_stats(policy, None, ids, prompt_length, attn)
                kl = (old_logprobs - reference_logprobs) * active
                rewards = -config.kl_coefficient * kl
                terminal = torch.tensor(
                    terminal_rewards_for_prompt[start + offset : start + end],
                    device="cuda",
                )
                rewards.scatter_add_(1, (lengths[offset:end] - 1).unsqueeze(1), terminal.unsqueeze(1))
                if episode_credit:
                    episode_parts.append((ids, prompt_length, attn, active, old_logprobs, old_values, rewards, kl))
                    continue
                advantages, returns = advantages_and_returns(
                    rewards, old_values, active, config.gae_lambda
                )
                groups.append((ids, prompt_length, attn, active, old_logprobs, advantages, returns, kl))
        if episode_credit:
            returns_by_response = episode_returns([(part[6], part[3]) for part in episode_parts])
            for (ids, length, attn, active, logprobs, values, _, kl), returns in zip(
                episode_parts, returns_by_response, strict=True,
            ):
                groups.append((ids, length, attn, active, logprobs, (returns - values) * active, returns, kl))
    return groups, {
        "valid": valid,
        "on_spec": on_spec,
        "scaffold_bonus_events": bonus_events,
        "scaffold_bonus_mass": bonus_mass,
        "response_tokens": tokens,
        "generation_seconds": generation_seconds,
        "prompt_batches": prompt_batches,
        **({"rollout_trace_sha256": trace.hexdigest(), "rollout_records": rollout_records} if capture_rollouts else {}),
    }


def ppo_step(policy, head, optimizer, params, groups, config, token_count):
    active_advantages = torch.cat([group[5][group[3]] for group in groups])
    anchor, center, scale = normalization_parts(active_advantages)
    total_loss = 0.0
    grad_norm = 0.0
    for _ in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        for ids, prompt_length, attention, mask, old_logprobs, advantages, returns, _ in groups:
            new_logprobs, values = token_stats(policy, head, ids, prompt_length, attention)
            ratio = (new_logprobs[mask] - old_logprobs[mask]).exp()
            advantage = (advantages[mask] - anchor - center) / scale
            clipped_ratio = ratio.clamp(1 - config.clip_range, 1 + config.clip_range)
            policy_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage).sum()
            value_loss = 0.5 * F.mse_loss(values[mask], returns[mask], reduction="sum")
            loss = (policy_loss + config.value_coefficient * value_loss) / token_count
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            loss.backward()
            total_loss += loss.detach().item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
    return total_loss / config.epochs, grad_norm


def run_matched(
    model_name, revision, tasks_path, config, *, adapter_dir=None, task_weight=1.0,
    reward_arms=(("task_only", 0.0), ("task_plus_scaffold", 0.25)),
    checkpoint_dir=None, commit_checkpoint=None, additional_only_arms=(), frequency_exponents=None,
    base_checkpoint_path=None, marginal_budgets=None,
    condition_on_scaffolds=False, full_scaffold_history=False, molecule_novelty_arms=(), episode_credit_arms=(),
    scored_attempt_history=False, latest_miss_episodes=0, visit_checkpoint=None, cross_attempt_gae=False,
    any_valid_scaffold_arms=(), capture_rollouts=False, all_valid_history_arms=(),
):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    split, tasks = load_tasks(tasks_path)
    if split != "development":
        raise ValueError("PPO requires the development split.")
    if checkpoint_dir is not None and (len(reward_arms) != 1 or commit_checkpoint is None):
        raise ValueError("Persistent checkpoints require one reward arm and a commit callback.")
    if checkpoint_dir is not None and additional_only_arms:
        raise ValueError("Additional-only reward is only supported in fresh uncheckpointed pilots.")
    if full_scaffold_history and (not condition_on_scaffolds or additional_only_arms
                                  or frequency_exponents or marginal_budgets):
        raise ValueError("Full scaffold history expects conditioned first-seen reward.")
    if (molecule_novelty_arms or episode_credit_arms) and not full_scaffold_history:
        raise ValueError("The novelty and episode pilots require full scaffold history.")
    if scored_attempt_history and (not full_scaffold_history or config.samples_per_prompt != 20):
        raise ValueError("Scored attempt history requires full scaffold history and 20 attempts per prompt.")
    if latest_miss_episodes and (
        config.samples_per_prompt != 20 or latest_miss_episodes < 2 or latest_miss_episodes > config.microbatch
        or reward_arms != (("diversity_only", 1.0),) or task_weight != 0.0
    ):
        raise ValueError("Latest-miss rollouts require multiple independent 20-attempt episodes and scaffold-only reward.")
    if cross_attempt_gae and not latest_miss_episodes:
        raise ValueError("Cross-attempt GAE expects the independent latest-miss episode runner.")
    if any_valid_scaffold_arms and (latest_miss_episodes or molecule_novelty_arms or episode_credit_arms
                                    or frequency_exponents or marginal_budgets or additional_only_arms):
        raise ValueError("The any-valid scaffold pilot requires the unchanged first-seen reward setup.")
    if not set(any_valid_scaffold_arms) <= {arm for arm, _ in reward_arms}:
        raise ValueError("Unknown any-valid scaffold reward arm.")
    if not set(all_valid_history_arms) <= set(any_valid_scaffold_arms) or (all_valid_history_arms and not full_scaffold_history):
        raise ValueError("All-valid prompt history requires full history and any-valid reward for each selected arm.")
    torch.manual_seed(config.seed)
    model_source = base_checkpoint_path or model_name
    tokenizer = AutoTokenizer.from_pretrained(model_source, revision=revision,
                                              local_files_only=base_checkpoint_path is not None)
    base = AutoModelForCausalLM.from_pretrained(
        model_source, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda"},
        local_files_only=base_checkpoint_path is not None,
    )
    policy = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM",
        r=config.lora_rank,
        lora_alpha=2 * config.lora_rank,
        lora_dropout=0,
        target_modules=["q_proj", "v_proj"],
    ))
    policy.eval()
    head = torch.nn.Linear(base.config.hidden_size, 1, device="cuda", dtype=torch.float32)
    initial_head = {key: value.detach().clone() for key, value in head.state_dict().items()}
    initial_adapter = {
        key: value.detach().clone() for key, value in get_peft_model_state_dict(policy).items()
    }
    params = [value for value in policy.parameters() if value.requires_grad] + list(head.parameters())
    def state_fingerprint(state):
        digest = sha256()
        for key, value in sorted(state.items()):
            digest.update(key.encode())
            digest.update(value.detach().float().cpu().numpy().tobytes())
        return digest.hexdigest()
    initialization = {"adapter_state_sha256": state_fingerprint(initial_adapter),
                      "value_head_state_sha256": state_fingerprint(initial_head)}
    arms = {}
    for arm, weight in reward_arms:
        additional_only = arm in additional_only_arms
        frequency_exponent = (frequency_exponents or {}).get(arm, 0.0)
        marginal_budget = (marginal_budgets or {}).get(arm, 0)
        molecule_novelty = arm in molecule_novelty_arms
        episode_credit = arm in episode_credit_arms
        any_valid_scaffold = arm in any_valid_scaffold_arms
        history_any_valid_scaffolds = arm in all_valid_history_arms
        set_peft_model_state_dict(policy, initial_adapter)
        head.load_state_dict(initial_head)
        optimizer = torch.optim.AdamW(params, lr=config.learning_rate)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        updates = []
        checkpoint_path = checkpoint_dir / "latest.pt" if checkpoint_dir is not None else None
        checkpoint_settings = {
            "model": model_name,
            "revision": revision,
            "tasks_sha256": sha256(Path(tasks_path).read_bytes()).hexdigest(),
            "settings": asdict(config),
            "arm": arm,
            "task_weight": task_weight,
            "scaffold_weight": weight,
        }
        if frequency_exponent:
            checkpoint_settings["frequency_exponent"] = frequency_exponent
        if marginal_budget:
            checkpoint_settings["marginal_budget"] = marginal_budget
        if condition_on_scaffolds:
            checkpoint_settings["condition_on_scaffolds"] = True
        if full_scaffold_history:
            checkpoint_settings["full_scaffold_history"] = True
        if scored_attempt_history:
            checkpoint_settings["scored_attempt_history"] = True
        if latest_miss_episodes:
            checkpoint_settings["latest_miss_episodes"] = latest_miss_episodes
        if cross_attempt_gae:
            checkpoint_settings["cross_attempt_gae"] = True
        if any_valid_scaffold:
            checkpoint_settings["any_valid_scaffold"] = True
        if history_any_valid_scaffolds:
            checkpoint_settings["history_any_valid_scaffolds"] = True
        if capture_rollouts:
            checkpoint_settings["capture_rollouts"] = True
        if molecule_novelty or episode_credit:
            checkpoint_settings.update(molecule_novelty=molecule_novelty, episode_credit=episode_credit)
        if checkpoint_path is not None and checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint["configuration"] != checkpoint_settings:
                raise ValueError("Checkpoint configuration differs from the requested run.")
            set_peft_model_state_dict(policy, checkpoint["adapter"])
            head.load_state_dict(checkpoint["value_head"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            updates = checkpoint["updates"]
            del checkpoint
            print(f"Resuming {arm} after update {len(updates)}/{config.updates}", flush=True)
        if visit_checkpoint is not None:
            visit_checkpoint(policy, tokenizer, len(updates), updates)
        for update in range(len(updates), config.updates):
            seed = config.seed + update
            torch.manual_seed(seed)
            started = perf_counter()
            with torch.no_grad():
                if latest_miss_episodes:
                    groups, counts = collect_latest_miss_rollouts(
                        policy, head, tokenizer, tasks, config, latest_miss_episodes,
                        cross_attempt_gae=cross_attempt_gae,
                    )
                else:
                    groups, counts = collect_rollouts(
                        policy, head, tokenizer, tasks, config, task_weight, weight,
                        additional_only=additional_only, frequency_exponent=frequency_exponent,
                        marginal_budget=marginal_budget,
                        condition_on_scaffolds=condition_on_scaffolds,
                        full_scaffold_history=full_scaffold_history,
                        molecule_novelty=molecule_novelty, episode_credit=episode_credit,
                        scored_attempt_history=scored_attempt_history,
                        any_valid_scaffold=any_valid_scaffold, capture_rollouts=capture_rollouts,
                        history_any_valid_scaffolds=history_any_valid_scaffolds,
                    )
            torch.cuda.synchronize()
            rollout_seconds = perf_counter() - started
            started = perf_counter()
            loss, grad_norm = ppo_step(
                policy, head, optimizer, params, groups, config, counts["response_tokens"]
            )
            torch.cuda.synchronize()
            optimization_seconds = perf_counter() - started
            samples = len(tasks) * config.samples_per_prompt * (latest_miss_episodes or 1)
            row = {
                **counts,
                "update": update + 1,
                "seed": seed,
                "samples": samples,
                "mean_task_reward": task_weight * counts["on_spec"] / samples,
                "mean_scaffold_bonus": weight * counts["scaffold_bonus_mass"] / samples,
                "rollout_seconds": rollout_seconds,
                "optimization_seconds": optimization_seconds,
                "ppo_loss": loss,
                "grad_norm": grad_norm,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            updates.append(row)
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = checkpoint_path.with_suffix(".tmp")
                torch.save({
                    "configuration": checkpoint_settings,
                    "adapter": get_peft_model_state_dict(policy),
                    "value_head": head.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "updates": updates,
                }, temporary_path)
                temporary_path.replace(checkpoint_path)
                commit_checkpoint()
            print(f"{arm} update {update + 1}/{config.updates}: "
                  f"{samples / rollout_seconds:.2f} rollouts/s, "
                  f"{row['peak_reserved_gib']:.2f} GiB reserved", flush=True)
            del groups
            if visit_checkpoint is not None:
                visit_checkpoint(policy, tokenizer, update + 1, updates)
        optimizer.zero_grad(set_to_none=True)
        adapter_delta = max(
            (value - initial_adapter[key]).abs().max().item()
            for key, value in get_peft_model_state_dict(policy).items()
        )
        if not adapter_delta > 0:
            raise RuntimeError(f"LoRA weights did not change for {arm}")
        if adapter_dir is not None:
            policy.peft_config["default"].revision = revision
            policy.peft_config["default"].base_model_name_or_path = model_name
            policy.save_pretrained(adapter_dir / arm, safe_serialization=True)
        del optimizer
        samples = sum(row["samples"] for row in updates)
        tokens = sum(row["response_tokens"] for row in updates)
        rollout_seconds = sum(row["rollout_seconds"] for row in updates)
        generation_seconds = sum(row["generation_seconds"] for row in updates)
        arms[arm] = {
            "task_weight": task_weight,
            "scaffold_weight": weight,
            "scaffold_reward": "additional_only" if additional_only else "first_seen",
            "samples": samples,
            "response_tokens": tokens,
            "rollouts_per_second": samples / rollout_seconds,
            "rollout_tokens_per_second": tokens / rollout_seconds,
            "generation_tokens_per_second": tokens / generation_seconds,
            "optimization_seconds": sum(row["optimization_seconds"] for row in updates),
            "peak_allocated_gib": max(row["peak_allocated_gib"] for row in updates),
            "peak_reserved_gib": max(row["peak_reserved_gib"] for row in updates),
            "lora_max_abs_delta": adapter_delta,
            "updates": updates,
        }
        if frequency_exponent:
            arms[arm].update(scaffold_reward="inverse_frequency", frequency_exponent=frequency_exponent)
        if marginal_budget:
            arms[arm].update(scaffold_reward="conditional_unique_in_subset", marginal_budget=marginal_budget)
        if full_scaffold_history:
            arms[arm]["scaffold_reward"] = "qualifying_scaffold_absent_from_prompt"
        if any_valid_scaffold:
            arms[arm]["scaffold_reward"] = "first_seen_valid_nonempty_scaffold_regardless_of_task_constraints"
            arms[arm]["prompt_history_eligibility"] = "all valid nonempty scaffolds" if history_any_valid_scaffolds else "qualifying scaffolds, unchanged from control"
        if molecule_novelty:
            arms[arm]["scaffold_reward"] = "morgan_tanimoto_molecule_novelty"
            arms[arm]["molecule_novelty"] = {"radius": 2, "bits": 2048, "chirality": True}
        if episode_credit:
            arms[arm]["credit_assignment"] = "undiscounted_token_return_over_full_prompt_episode"
        if cross_attempt_gae:
            arms[arm]["credit_assignment"] = "token_GAE_across_all_20_responses_with_separate_batch_episodes"
    return {
        "model": model_name,
        "revision": revision,
        "split": split,
        "task_ids": [task.id for task in tasks],
        "settings": asdict(config),
        "initialization": initialization,
        "rollout_chunk_size": 1 if condition_on_scaffolds else ROLLOUT_CHUNK_SIZE,
        **({"rollout_chunk_size": latest_miss_episodes, "independent_episodes_per_prompt": latest_miss_episodes,
            "prompt_policy": "concise_cold_start"} if latest_miss_episodes else {}),
        **({"scaffold_conditioning": ("ring request and full history with per-arm eligibility; reset per prompt batch" if all_valid_history_arms else "ring request and all previously discovered qualifying scaffolds; reset per prompt batch")
            if full_scaffold_history else "ring request and up to two most recently discovered qualifying scaffolds; reset per prompt batch"}
           if condition_on_scaffolds else {}),
        **({"scored_attempt_history": "all earlier attempts in this prompt batch with RDKit outcomes"}
           if scored_attempt_history else {}),
        "sampler": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
        "gpu": torch.cuda.get_device_name(),
        "gpu_capacity_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "torch": str(torch.__version__),
        "arms": arms,
    }
