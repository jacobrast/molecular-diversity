"""Small sequential-string curriculum with bounded, resumable on-policy updates."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
from os import link
from pathlib import Path
from statistics import mean
from time import monotonic
from molrl.string_curriculum import BUDGET, prompt, score, initial_history, episode_summary, advantages


def fingerprint(state):
    h=sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


class WindowEnded(Exception):
    pass


def sampled_response_positions(row, *, answer_only=False):
    forced = set(row.get("forced_token_positions", ()))
    start = 0
    if answer_only:
        if not row["reasoning_complete"] or row["malformed_reasoning_boundary"]:
            return []
        start = row["reasoning_tokens"] + 1
    return [i for i in range(start, row["response_tokens"]) if i not in forced]


def run(protocol, model_path, destination, publish, task_api=None, *, evaluation_logits_processor=None,
        evaluation_thinking_logits_processor=None, training_trace_feedback=None, shared_rollout=None,
        through_update=None):
    import gc
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    root=Path(destination);root.mkdir(parents=True, exist_ok=True)
    cfg=protocol['settings'];deadline=datetime.fromisoformat(protocol['deadline_utc'])
    if through_update is not None and (
        len(protocol['phases']) != 1 or not 1 <= through_update <= protocol['phases'][0]['updates']
    ):
        raise ValueError("A resumable segment requires one phase and a scheduled update")
    if evaluation_thinking_logits_processor is not None and cfg.get("evaluation_thinking_budget_tokens") is None:
        raise ValueError("A thinking logits processor requires thinking-mode evaluation")
    answer_only_ppo = cfg.get("training_answer_only_ppo", False)
    if answer_only_ppo and cfg.get("training_thinking_budget_tokens") is None:
        raise ValueError("Answer-only PPO requires a separate thinking boundary")
    if training_trace_feedback is not None and not answer_only_ppo:
        raise ValueError("Trace feedback supplements final-answer PPO")
    if cfg.get("training_thinking_budget_tokens") is not None and cfg.get("reuse_sampling_logprobs", False):
        raise ValueError("Thinking PPO recomputes old sampled-action log probabilities by teacher replay")
    device=cfg.get('device','cuda')
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS requested but unavailable')
    def check_time():
        if datetime.now(timezone.utc)>=deadline-timedelta(seconds=40):
            raise WindowEnded()
    make_prompt=task_api.prompt if task_api else prompt
    score_batch=getattr(task_api,'score_batch',None)
    score_output=(task_api.score if task_api else score) if score_batch is None else None
    make_initial_history=task_api.initial_history if task_api else initial_history
    summarize_episode=task_api.episode_summary if task_api else episode_summary
    metric_key=task_api.metric_key if task_api else 'new_valid_strings'
    check_time();begun_all=monotonic();torch.manual_seed(protocol.get('initialization_seed',protocol['seed']))
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    tok=AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side='left'
    assert cfg['precision']=='FP16'
    model_dtype=torch.float32 if device=='cpu' else torch.float16
    base=AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=model_dtype).to(device)
    assert getattr(base.config, 'attention_dropout', 0.)==0.
    policy=get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=cfg['rank'], lora_alpha=cfg['alpha'],
                                          lora_dropout=0., target_modules=['q_proj','v_proj']))
    if cfg.get('gradient_checkpointing',True):
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        policy.enable_input_require_grads()
    policy.eval()
    initial={k:v.detach().clone() for k,v in get_peft_model_state_dict(policy).items()}
    initial_hash=fingerprint(initial);params=[p for p in policy.parameters() if p.requires_grad]
    if 'expected_initial_hash' in protocol:assert initial_hash==protocol['expected_initial_hash']
    assert all(p.dtype==torch.float32 for p in params),'FP32 adapter parameters required for gradient scaling.'
    eos=base.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    generation=GenerationConfig(max_new_tokens=cfg['max_new_tokens'], do_sample=True, temperature=1., top_p=1., top_k=0,
                                eos_token_id=eos, pad_token_id=tok.pad_token_id,
                                return_dict_in_generate=True, output_scores=True)
    hardware=torch.cuda.get_device_name() if device=='cuda' else ('Apple Metal Performance Shaders' if device=='mps' else 'CPU')
    publish({'kind':'initialization','initial_hash':initial_hash,'gpu':hardware,'device':device,
             'model':protocol['model'],'revision':protocol['revision']})

    def rollout(stage, initials, seed, evaluation=False):
        check_time();policy.eval();started=monotonic()
        histories=[list(h) for h in initials];rows=[[] for h in initials]
        thinking_budget = cfg.get("evaluation_thinking_budget_tokens" if evaluation else "training_thinking_budget_tokens")
        thinking_prefill = cfg.get("evaluation_thinking_prefill" if evaluation else "training_thinking_prefill", "")
        thinking_tag_at = cfg.get("evaluation_thinking_tag_at" if evaluation else "training_thinking_tag_at")
        if thinking_prefill:
            if thinking_budget is None:
                raise ValueError("A thinking prefill requires thinking mode")
            prefill_tokens = len(tok.encode(thinking_prefill, add_special_tokens=False))
            thinking_budget -= prefill_tokens
            if thinking_budget < 0:
                raise ValueError("The thinking prefill exceeds the thinking budget")
        collect_sampling = (
            cfg.get("evaluation_collect_sampling_logprobs", True) if evaluation
            else thinking_budget is None or cfg.get("training_collect_sampling_logprobs", False)
        )
        if thinking_budget is not None:
            from molrl.generation import (
                DelayedThinkingTag, FinalAnswerBudget, ThinkingBudget, forced_reasoning_positions, strict_reasoning_answer,
            )

            thinking_start = tok.convert_tokens_to_ids("<think>")
            thinking_end = tok.convert_tokens_to_ids("</think>")
            if any(token is None or token == tok.unk_token_id for token in (thinking_start, thinking_end)):
                raise ValueError("Thinking evaluation requires dedicated boundary tokens")
            if evaluation_logits_processor is not None:
                raise ValueError("The repeat-decoding processor expects non-thinking output")
            if thinking_tag_at is not None:
                marker = tok.encode("\nCandidate:", add_special_tokens=False)
                if not 0 < thinking_tag_at < thinking_budget - len(marker):
                    raise ValueError("A delayed tag must leave room for a candidate before thinking ends")
        for step in range(BUDGET):
            check_time();torch.manual_seed(seed+step)
            prompts=[make_prompt(stage,h,evaluation) for h in histories]
            rendered=[tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,
                                              add_generation_prompt=True,enable_thinking=thinking_budget is not None) + thinking_prefill
                      for p in prompts]
            encoded=tok(rendered,add_special_tokens=False,padding=True,return_tensors='pt').to(device)
            width=encoded.input_ids.shape[1];tick=monotonic()
            generation_options = {"output_scores": False} if not collect_sampling else {}
            if evaluation:
                generation_options.update(cfg.get("evaluation_sampler", {}))
            if thinking_budget is not None or (evaluation and evaluation_logits_processor is not None and step):
                from transformers import LogitsProcessorList

                processors = LogitsProcessorList()
                if thinking_budget is not None:
                    processors.append(ThinkingBudget(width, thinking_budget, thinking_end))
                    processors.append(FinalAnswerBudget(width, cfg["max_new_tokens"], thinking_end, eos[0]))
                    if thinking_tag_at is not None:
                        processors.append(DelayedThinkingTag(width, thinking_tag_at, marker, thinking_end))
                    if evaluation and evaluation_thinking_logits_processor is not None and step:
                        processors.append(evaluation_thinking_logits_processor(rows, width, eos, thinking_start, thinking_end))
                    generation_options["max_new_tokens"] = thinking_budget + cfg["max_new_tokens"] + 1
                else:
                    processors.append(evaluation_logits_processor(rows, width, eos))
                generation_options["logits_processor"] = processors
            with torch.no_grad():
                out=policy.generate(**encoded,generation_config=generation,use_model_defaults=False,use_cache=True,
                                    **generation_options)
            seconds=monotonic()-tick
            batch_rows=[]
            for i in range(len(initials)):
                tokens=out.sequences[i,width:].tolist()
                length=next((j+1 for j,t in enumerate(tokens) if t in eos),len(tokens))
                tokens=tokens[:length]
                trace = {}
                if thinking_budget is not None:
                    answer, reasoning_tokens, malformed = strict_reasoning_answer(
                        tokens, thinking_start, thinking_end
                    )
                    raw = tok.decode(answer, skip_special_tokens=True) if answer is not None else ""
                    trace = {
                        "raw_completion": thinking_prefill + tok.decode(tokens, skip_special_tokens=False),
                        "reasoning_complete": reasoning_tokens < len(tokens),
                        "reasoning_tokens": reasoning_tokens,
                        "malformed_reasoning_boundary": malformed,
                        "reasoning_forced": reasoning_tokens == thinking_budget and reasoning_tokens < len(tokens),
                        "answer_capped": (
                            answer is not None and len(answer) >= cfg["max_new_tokens"]
                            and (len(answer) > cfg["max_new_tokens"] or tokens[-1] not in eos)
                        ),
                        "forced_token_positions": forced_reasoning_positions(
                            tokens, thinking_end, thinking_budget, cfg["max_new_tokens"], eos[0]
                        ),
                    }
                    if thinking_prefill:
                        trace.update(thinking_prefill=thinking_prefill, thinking_prefill_tokens=prefill_tokens)
                    if thinking_tag_at is not None:
                        marker_end = thinking_tag_at + len(marker)
                        inserted = reasoning_tokens >= marker_end and tokens[thinking_tag_at:marker_end] == marker
                        trace['thinking_tag_inserted'] = inserted
                        if inserted:
                            trace['forced_token_positions'] = list(range(thinking_tag_at, marker_end)) + trace['forced_token_positions']
                else:
                    raw=tok.decode(tokens,skip_special_tokens=True)
                # Transfer the selected log probabilities together. Reading one
                # scalar at a time synchronizes the GPU on every response token.
                sampling = None
                if collect_sampling:
                    sampling = torch.stack([
                        torch.log_softmax(out.scores[j][i].float(), -1)[t] for j, t in enumerate(tokens)
                    ]).cpu().tolist()
                pids=encoded.input_ids[i][encoded.attention_mask[i].bool()].tolist()
                row=dict(stage=stage,attempt=step+1,batch_index=i,batch_rng_seed=seed+step,
                         prompt=prompts[i],rendered_prompt=rendered[i],history_before=list(histories[i]),
                         raw_output=raw,prompt_token_ids=pids,response_token_ids=tokens,
                         prompt_tokens=len(pids),response_tokens=length,sampling_logprobs=sampling,
                         truncated=tokens[-1] not in eos,batch_generation_seconds=seconds,**trace)
                if score_batch is None:
                    row.update(score_output(raw,histories[i],stage))
                    rows[i].append(row);histories[i].append(raw)
                else:
                    batch_rows.append(row)
            del out, encoded
            if score_batch is not None:
                scored_batch=score_batch(batch_rows,histories,stage)
                for row,scored,episode,history in zip(batch_rows,scored_batch,rows,histories,strict=True):
                    row.update(scored)
                    episode.append(row);history.append(scored)
            interval = cfg.get("rollout_progress_interval")
            if interval and (step + 1) % interval == 0:
                mode = "evaluation" if evaluation else "training"
                print(f"STRING ROLLOUT {mode} {stage}: {step + 1}/{BUDGET} attempts per episode", flush=True)
            # MPS uses unified memory and otherwise retains the progressively
            # larger generation workspaces for every history length.  Releasing
            # the cache here is numerically inert and prevents macOS swap
            # thrashing on long full-history episodes.
            if device=='mps':
                gc.collect();torch.mps.empty_cache()
        episodes=[dict(stage=stage,episode=i,rows=r,**summarize_episode(r,initials[i])) for i,r in enumerate(rows)]
        return episodes,monotonic()-started

    def action_positions(row):
        answer = sampled_response_positions(row, answer_only=answer_only_ppo)
        return answer + [index for index, _ in row.get("trace_action_advantages", ())]

    def rollout_for_update(stage, update, seed):
        size = cfg['episodes_per_update']
        if shared_rollout is None or update != shared_rollout[0]:
            return rollout(stage, [[] for _ in range(size)], seed)
        cache = Path(shared_rollout[1])
        identity = {"stage": stage, "seed": seed, "episodes": size, "model": protocol['model'],
                    "revision": protocol['revision'], "adapter": fingerprint(get_peft_model_state_dict(policy))}
        if cache.is_file():
            saved = json.loads(cache.read_text())
            episodes = saved["episodes"]
            if saved["identity"] != identity or len(episodes) != size or any(
                row["prompt"] != make_prompt(stage, row["history_before"], False)
                for episode in episodes for row in episode["rows"]
            ):
                raise ValueError("Shared first rollout does not match the requested policy and prompts")
            print(f"STRING SHARED ROLLOUT reused for update {update}", flush=True)
            return episodes, 0.0
        episodes, seconds = rollout(stage, [[] for _ in range(size)], seed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.tmp')
        temporary.write_text(json.dumps({"identity": identity, "episodes": episodes}, allow_nan=False) + '\n')
        temporary.replace(cache)
        print(f"STRING SHARED ROLLOUT committed for update {update}", flush=True)
        return episodes, seconds

    def stats(samples):
        seqs=[r['prompt_token_ids']+r['response_token_ids'] for r in samples]
        width=max(map(len,seqs));ids=torch.full((len(seqs),width),tok.pad_token_id,device=device,dtype=torch.long)
        attn=torch.zeros_like(ids)
        for i,seq in enumerate(seqs):ids[i,:len(seq)]=torch.tensor(seq,device=device);attn[i,:len(seq)]=1
        positions=(attn.cumsum(1)-1).clamp_min(0)
        hidden=policy.get_base_model().model(input_ids=ids,attention_mask=attn,position_ids=positions,use_cache=False).last_hidden_state
        batch_indices=[];prediction_positions=[];labels=[];lengths=[]
        for i,r in enumerate(samples):
                actions = action_positions(r)
                lengths.append(len(actions))
                batch_indices.extend([i] * len(actions))
                prediction_positions.extend(r["prompt_tokens"] - 1 + action for action in actions)
                labels.extend(r["response_token_ids"][action] for action in actions)
        selected=hidden[batch_indices,prediction_positions]
        labels=torch.tensor(labels,device=device)

        def action_logprobs(features, targets):
            logits = policy.get_base_model().lm_head(features).float()
            return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, -1)

        chunk_size = cfg.get("replay_logit_chunk_size")
        if chunk_size:
            from torch.utils.checkpoint import checkpoint

            chunks = zip(selected.split(chunk_size), labels.split(chunk_size))
            if torch.is_grad_enabled():
                lp = torch.cat([checkpoint(action_logprobs, h, y, use_reentrant=False) for h, y in chunks])
            else:
                lp = torch.cat([action_logprobs(h, y) for h, y in chunks])
        else:
            lp = action_logprobs(selected, labels)
        return list(lp.split(lengths))

    def evaluate(name,stage):
        all_episodes=[]
        eval_cfg=task_api.evaluation_spec(stage) if task_api else protocol['evaluation']
        eval_seed=protocol['evaluation_seed']+eval_cfg.get('seed_offset',0)
        for ci,condition in enumerate(eval_cfg['history_conditions']):
            cache=root/'evaluation'/name/f'{condition}.json'
            if cache.exists():episodes=json.loads(cache.read_text())
            else:
                n=eval_cfg['episodes_per_history_condition']
                initials=[[] if condition=='empty' else make_initial_history(stage,eval_seed+ci*1000+i,
                           eval_cfg['prefilled_size']) for i in range(n)]
                episodes,_=rollout(stage,initials,eval_seed+ci*1000,True)
                for ep in episodes:ep.update(condition=name,history_condition=condition)
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                temporary.write_text(json.dumps(episodes, allow_nan=False) + "\n")
                temporary.replace(cache)
                publish({'kind':'evaluation_commit','condition':name,'history_condition':condition})
            all_episodes+=episodes
            print(f"STRING EVAL {name} {condition}: new={mean(e[metric_key] for e in episodes):.2f}/20, valid={mean(e['validity_rate'] for e in episodes):.3f}, full20={sum(e['full_twenty'] for e in episodes)}/{len(episodes)}",flush=True)
        return all_episodes

    def save_adapter(name,update):
        dest=root/'adapters'/name/f'update-{update:02d}';dest.mkdir(parents=True,exist_ok=True)
        policy.peft_config['default'].base_model_name_or_path=protocol['model']
        policy.peft_config['default'].revision=protocol['revision']
        policy.save_pretrained(dest,safe_serialization=True)

    def commit_checkpoint(phase, update, latest):
        name = phase['name']
        if phase.get('save_optimizer_checkpoints'):
            checkpoint = root / 'training_checkpoints' / f'{name}-{update:02d}.pt'
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            if not checkpoint.exists():
                link(latest, checkpoint)
        save_adapter(name, update)
        phase_evaluation(phase, update)

    summary=dict(model=protocol['model'],revision=protocol['revision'],initial_hash=initial_hash,
                 gpu=hardware,device=device,settings=cfg,phases={},status='running')
    def phase_evaluation(phase,update):
        if 'evaluation_plan' in phase:
            for job in phase['evaluation_plan'].get(str(update),[]):evaluate(job['name'],job['stage'])
        else:
            evaluate(phase['name']+str(update)+'_'+phase['stage'],phase['stage'])
            if phase['name']=='text':evaluate('text4_smiles','smiles')
    try:
        baseline_jobs=protocol.get('baseline_evaluations',[{'name':'pretrained_text','stage':'text'},{'name':'pretrained_smiles','stage':'smiles'}])
        for job in baseline_jobs:evaluate(job['name'],job['stage'])
        for phase in protocol['phases']:
            name,stage=phase['name'],phase['stage']
            if phase['reset']:set_peft_model_state_dict(policy,initial)
            if phase.get('adapter_path'):
                from safetensors.torch import load_file
                folder=Path(phase['adapter_path'].replace('{run_root}',str(root)))
                file=folder/'adapter_model.safetensors'
                if phase.get('adapter_file_sha256'):assert sha256(file.read_bytes()).hexdigest()==phase['adapter_file_sha256']
                set_peft_model_state_dict(policy,load_file(file))
            phase_initial_hash=fingerprint(get_peft_model_state_dict(policy))
            checkpoints=phase.get('checkpoints',[4,8])
            optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            scaler=(torch.amp.GradScaler('cuda',init_scale=cfg['gradient_scaler_initial_scale'])
                    if device=='cuda' else None)
            updates=[];latest=root/f'{name}_latest.pt'
            if latest.exists():
                saved=torch.load(latest,map_location='cpu',weights_only=False)
                assert saved['phase_initial_hash']==phase_initial_hash and saved['protocol']==protocol
                set_peft_model_state_dict(policy,saved['adapter']);optimizer.load_state_dict(saved['optimizer'])
                if scaler is not None:scaler.load_state_dict(saved['scaler'])
                updates=saved['updates'];del saved
                print(f'STRING RESUME {name} after {len(updates)} updates',flush=True)
                # A preemption just before an evaluation commit must not drop that checkpoint.
                if len(updates) in checkpoints:
                    commit_checkpoint(phase, len(updates), latest)
            elif '0' in phase.get('evaluation_plan',{}):phase_evaluation(phase,0)
            endpoint = phase['updates'] if through_update is None else through_update
            for update in range(len(updates)+1,endpoint+1):
                check_time();tick=monotonic()
                phase_offset=0 if stage=='text' else 100000
                training_stages=phase.get('training_stages',[stage])
                rollout_stage=training_stages[(update-1)%len(training_stages)]
                if task_api:task_api.validate_training_stage(rollout_stage)
                episodes,rollout_seconds=rollout_for_update(rollout_stage,update,protocol['seed']+phase_offset+update*1000)
                trace_metrics = training_trace_feedback(episodes, tok) if training_trace_feedback is not None else None
                if trace_metrics is not None:
                    print(f"STRING TRACE FEEDBACK {name} {update}: {json.dumps(trace_metrics, allow_nan=False)}", flush=True)
                adv=advantages([[r.get('ppo_reward', r['reward']) for r in e['rows']] for e in episodes])
                samples=[]
                # Group equal attempt positions across episodes.  Their prompt
                # lengths are similar, which avoids large padding overhead on
                # local accelerators without changing the accumulated gradient.
                for t in range(BUDGET):
                    for i,ep in enumerate(episodes):
                        r=ep['rows'][t];r['advantage']=adv[i][t];samples.append(r)
                sampled_attempts = len(samples)
                if answer_only_ppo:
                    samples = [row for row in samples if action_positions(row)]
                policy.eval();old=[];sampling_errors=[]
                if cfg.get("rollout_progress_interval"):
                    print(f"STRING PPO {name} {update}/{phase['updates']}: replaying old policy", flush=True)
                if cfg.get('reuse_sampling_logprobs',False):
                    old=[torch.tensor(r['sampling_logprobs'],device=device) for r in samples]
                    sampling_errors=[0.]
                else:
                    with torch.no_grad():
                        for start in range(0,len(samples),cfg['microbatch']):
                            batch=samples[start:start+cfg['microbatch']]
                            for r,lp in zip(batch,stats(batch)):
                                old.append(lp.detach())
                                if r['sampling_logprobs'] is not None:
                                    action_logs = [r['sampling_logprobs'][index] for index in action_positions(r)]
                                    sampling_errors.extend(abs(a-b) for a,b in zip(lp.cpu().tolist(),action_logs))
                if sampling_errors:
                    assert max(sampling_errors)<1.,'Sampling/teacher probability mismatch exceeds1nat; stopped.'
                zero_adv=all(r['advantage']==0 and not r.get('trace_action_advantages') for r in samples)
                epoch_rows=[];policy.train()
                if not zero_adv:
                    for epoch in range(cfg['epochs']):
                        check_time();optimizer.zero_grad(set_to_none=True);actor_sum=0.
                        for start in range(0,len(samples),cfg['microbatch']):
                            batch=samples[start:start+cfg['microbatch']]
                            lps=stats(batch);loss=0.
                            for j,(r,lp) in enumerate(zip(batch,lps)):
                                ratio=(lp-old[start+j]).exp();a=r['advantage']
                                trace_actions = r.get('trace_action_advantages')
                                if trace_actions:
                                    final_actions = len(lp) - len(trace_actions)
                                    a = lp.new_tensor([a] * final_actions + [credit for _, credit in trace_actions])
                                loss=loss-torch.minimum(ratio*a,ratio.clamp(1-cfg['clip'],1+cfg['clip'])*a).sum()/sampled_attempts
                            (scaler.scale(loss).backward() if scaler is not None else loss.backward())
                            actor_sum+=float(loss.detach())
                            if device=='mps':
                                del lps,loss
                                gc.collect();torch.mps.empty_cache()
                        if scaler is not None:scaler.unscale_(optimizer)
                        norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True))
                        if scaler is not None:
                            scaler.step(optimizer);scaler.update();scale=scaler.get_scale()
                        else:
                            optimizer.step();scale=None
                        epoch_rows.append(dict(epoch=epoch+1,actor_loss=actor_sum,gradient_norm=norm,gradient_scale=scale))
                        if cfg.get("rollout_progress_interval"):
                            print(f"STRING PPO {name} {update}: epoch {epoch + 1}/{cfg['epochs']} committed", flush=True)
                policy.eval();deltas=[];kl=[];clipped=[]
                if cfg.get('diagnostics_after_update',True):
                    with torch.no_grad():
                        for start in range(0,len(samples),cfg['microbatch']):
                            batch=samples[start:start+cfg['microbatch']]
                            for j,(r,lp) in enumerate(zip(batch,stats(batch))):
                                diff=lp-old[start+j];ratio=diff.exp()
                                r['old_logprobs']=old[start+j].cpu().tolist();r['new_logprobs']=lp.cpu().tolist()
                                trace_actions = r.get('trace_action_advantages', ())
                                final_count = len(diff) - len(trace_actions)
                                alignment = r['advantage'] * diff[:final_count].sum()
                                if trace_actions:
                                    alignment += (diff[final_count:] * diff.new_tensor([credit for _, credit in trace_actions])).sum()
                                deltas.append(float(alignment))
                                kl.append(float((ratio-1-diff).mean()));clipped.append(float(((ratio<.8)|(ratio>1.2)).float().mean()))
                else:
                    for r,lp in zip(samples,old):r['old_logprobs']=lp.cpu().tolist()
                row=dict(phase=name,stage=rollout_stage,update=update,episodes=episodes,zero_advantage=zero_adv,
                         optimizer_steps=len(epoch_rows),epoch_diagnostics=epoch_rows,
                         mean_episode_reward=mean(sum(r['reward'] for r in e['rows']) for e in episodes),
                         mean_coverage=mean(e[metric_key] for e in episodes),
                         validity=mean(e['validity_rate'] for e in episodes),
                         response_tokens=sum(r['response_tokens'] for ep in episodes for r in ep['rows']),
                         rollout_seconds=rollout_seconds,seconds=monotonic()-tick,
                         mean_sampling_teacher_abs_delta=mean(sampling_errors) if sampling_errors else None,
                         max_sampling_teacher_abs_delta=max(sampling_errors) if sampling_errors else None,
                         approximate_kl=mean(kl) if kl else None,clip_fraction=mean(clipped) if clipped else None,
                         advantage_logprob_alignment=mean(deltas) if deltas else None,
                         peak_reserved_gib=(torch.cuda.max_memory_reserved()/2**30 if device=='cuda' else None))
                if answer_only_ppo:
                    answer_lengths = [len(lp) - len(sample.get('trace_action_advantages', ())) for sample, lp in zip(samples, old)]
                    row.update(ppo_answer_attempts=sum(bool(length) for length in answer_lengths), ppo_answer_tokens=sum(answer_lengths))
                if trace_metrics is not None:
                    row['trace_training'] = trace_metrics
                updates.append(row)
                temp=root/f'{name}_latest.tmp'
                torch.save(dict(protocol=protocol,phase_initial_hash=phase_initial_hash,
                                adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(policy).items()},
                                optimizer=optimizer.state_dict(),scaler=scaler.state_dict() if scaler is not None else None,updates=updates),temp)
                temp.replace(latest);publish({'kind':'update','phase':name,'row':row})
                memory=('n/a' if row['peak_reserved_gib'] is None else f"{row['peak_reserved_gib']:.2f}GiB")
                gap = row['max_sampling_teacher_abs_delta']
                gap_text = "n/a" if gap is None else f"{gap:.3f}"
                print(f"STRING TRAIN {name} {update}/{phase['updates']}: reward={row['mean_episode_reward']:.2f} coverage={row['mean_coverage']:.2f}/20 valid={row['validity']:.3f} steps={row['optimizer_steps']} sec={row['seconds']:.1f} memory={memory} prob_gap_max={gap_text}",flush=True)
                del samples,old,episodes;gc.collect()
                if device=='cuda':torch.cuda.empty_cache()
                elif device=='mps':torch.mps.empty_cache()
                if update in checkpoints:
                    commit_checkpoint(phase, update, latest)
            summary['phases'][name]=dict(updates=len(updates),phase_initial_hash=phase_initial_hash,
                                       final_hash=fingerprint(get_peft_model_state_dict(policy)))
            del optimizer
        summary['status'] = 'checkpoint complete' if through_update is not None and through_update < phase['updates'] else 'complete'
    except WindowEnded:
        summary['status']='partial: reached original authorized pilot deadline'
    summary['elapsed_seconds']=monotonic()-begun_all
    temporary = root / 'training_summary.tmp'
    temporary.write_text(json.dumps(summary,allow_nan=False)+'\n')
    temporary.replace(root / 'training_summary.json')
    publish({'kind':'finished','status':summary['status']})
    return summary
