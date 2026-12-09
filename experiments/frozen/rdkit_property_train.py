"""Small sequential-string curriculum with bounded, resumable on-policy updates."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256
import json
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


def run(protocol, model_path, destination, publish, task_api=None):
    import gc
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    root=Path(destination);root.mkdir(parents=True, exist_ok=True)
    cfg=protocol['settings'];deadline=datetime.fromisoformat(protocol['deadline_utc'])
    def check_time():
        if datetime.now(timezone.utc)>=deadline-timedelta(seconds=40):
            raise WindowEnded()
    make_prompt=task_api.prompt if task_api else prompt
    score_output=task_api.score if task_api else score
    make_initial_history=task_api.initial_history if task_api else initial_history
    summarize_episode=task_api.episode_summary if task_api else episode_summary
    metric_key=task_api.metric_key if task_api else 'new_valid_strings'
    check_time();begun_all=monotonic();torch.manual_seed(protocol.get('initialization_seed',protocol['seed']))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    tok=AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side='left'
    assert cfg['precision']=='FP16'
    base=AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float16, device_map={'':'cuda'})
    assert getattr(base.config, 'attention_dropout', 0.)==0.
    policy=get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=cfg['rank'], lora_alpha=cfg['alpha'],
                                          lora_dropout=0., target_modules=['q_proj','v_proj']))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.enable_input_require_grads();policy.eval()
    initial={k:v.detach().clone() for k,v in get_peft_model_state_dict(policy).items()}
    initial_hash=fingerprint(initial);params=[p for p in policy.parameters() if p.requires_grad]
    if 'expected_initial_hash' in protocol:assert initial_hash==protocol['expected_initial_hash']
    assert all(p.dtype==torch.float32 for p in params),'FP32 adapter parameters required for gradient scaling.'
    eos=base.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    generation=GenerationConfig(max_new_tokens=cfg['max_new_tokens'], do_sample=True, temperature=1., top_p=1., top_k=0,
                                eos_token_id=eos, pad_token_id=tok.pad_token_id,
                                return_dict_in_generate=True, output_scores=True)
    publish({'kind':'initialization','initial_hash':initial_hash,'gpu':torch.cuda.get_device_name(),
             'model':protocol['model'],'revision':protocol['revision']})

    def rollout(stage, initials, seed, evaluation=False):
        check_time();policy.eval();started=monotonic()
        histories=[list(h) for h in initials];rows=[[] for h in initials]
        for step in range(BUDGET):
            check_time();torch.manual_seed(seed+step)
            prompts=[make_prompt(stage,h,evaluation) for h in histories]
            rendered=[tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,
                                              add_generation_prompt=True,enable_thinking=False) for p in prompts]
            encoded=tok(rendered,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
            width=encoded.input_ids.shape[1];tick=monotonic()
            with torch.no_grad():
                out=policy.generate(**encoded,generation_config=generation,use_model_defaults=False,use_cache=True)
            seconds=monotonic()-tick
            for i in range(len(initials)):
                tokens=out.sequences[i,width:].tolist()
                length=next((j+1 for j,t in enumerate(tokens) if t in eos),len(tokens))
                tokens=tokens[:length]
                raw=tok.decode(tokens,skip_special_tokens=True)
                sampling=[float(torch.log_softmax(out.scores[j][i].float(),-1)[t]) for j,t in enumerate(tokens)]
                pids=encoded.input_ids[i][encoded.attention_mask[i].bool()].tolist()
                scored=score_output(raw,histories[i],stage)
                row=dict(stage=stage,attempt=step+1,batch_index=i,batch_rng_seed=seed+step,
                         prompt=prompts[i],rendered_prompt=rendered[i],history_before=list(histories[i]),
                         raw_output=raw,prompt_token_ids=pids,response_token_ids=tokens,
                         prompt_tokens=len(pids),response_tokens=length,sampling_logprobs=sampling,
                         truncated=tokens[-1] not in eos,batch_generation_seconds=seconds,**scored)
                rows[i].append(row);histories[i].append(raw)
            del out, encoded
        episodes=[dict(stage=stage,episode=i,rows=r,**summarize_episode(r,initials[i])) for i,r in enumerate(rows)]
        return episodes,monotonic()-started

    def stats(samples):
        seqs=[r['prompt_token_ids']+r['response_token_ids'] for r in samples]
        width=max(map(len,seqs));ids=torch.full((len(seqs),width),tok.pad_token_id,device='cuda',dtype=torch.long)
        attn=torch.zeros_like(ids)
        for i,seq in enumerate(seqs):ids[i,:len(seq)]=torch.tensor(seq,device='cuda');attn[i,:len(seq)]=1
        positions=(attn.cumsum(1)-1).clamp_min(0)
        hidden=policy.get_base_model().model(input_ids=ids,attention_mask=attn,position_ids=positions,use_cache=False).last_hidden_state
        batch_indices=[];prediction_positions=[];labels=[];lengths=[]
        for i,r in enumerate(samples):
            n=r['response_tokens'];lengths.append(n)
            batch_indices.extend([i]*n);prediction_positions.extend(range(r['prompt_tokens']-1,r['prompt_tokens']+n-1));labels.extend(r['response_token_ids'])
        selected=hidden[batch_indices,prediction_positions]
        logits=policy.get_base_model().lm_head(selected).float()
        labels=torch.tensor(labels,device='cuda')
        lp=logits.gather(-1,labels[:,None]).squeeze(-1)-torch.logsumexp(logits,-1)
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
                cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(episodes,allow_nan=False)+'\n')
                publish({'kind':'evaluation_commit','condition':name,'history_condition':condition})
            all_episodes+=episodes
            print(f"STRING EVAL {name} {condition}: new={mean(e[metric_key] for e in episodes):.2f}/20, valid={mean(e['validity_rate'] for e in episodes):.3f}, full20={sum(e['full_twenty'] for e in episodes)}/{len(episodes)}",flush=True)
        return all_episodes

    def save_adapter(name,update):
        dest=root/'adapters'/name/f'update-{update:02d}';dest.mkdir(parents=True,exist_ok=True)
        policy.peft_config['default'].base_model_name_or_path=protocol['model']
        policy.peft_config['default'].revision=protocol['revision']
        policy.save_pretrained(dest,safe_serialization=True)

    summary=dict(model=protocol['model'],revision=protocol['revision'],initial_hash=initial_hash,
                 gpu=torch.cuda.get_device_name(),settings=cfg,phases={},status='running')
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
            scaler=torch.amp.GradScaler('cuda',init_scale=cfg['gradient_scaler_initial_scale'])
            updates=[];latest=root/f'{name}_latest.pt'
            if latest.exists():
                saved=torch.load(latest,map_location='cpu',weights_only=False)
                assert saved['phase_initial_hash']==phase_initial_hash and saved['protocol']==protocol
                set_peft_model_state_dict(policy,saved['adapter']);optimizer.load_state_dict(saved['optimizer'])
                scaler.load_state_dict(saved['scaler'])
                updates=saved['updates'];del saved
                print(f'STRING RESUME {name} after {len(updates)} updates',flush=True)
                # A preemption just before an evaluation commit must not drop that checkpoint.
                if len(updates) in checkpoints:
                    restored_update=len(updates)
                    save_adapter(name,restored_update);phase_evaluation(phase,restored_update)
            elif '0' in phase.get('evaluation_plan',{}):phase_evaluation(phase,0)
            for update in range(len(updates)+1,phase['updates']+1):
                check_time();tick=monotonic()
                phase_offset=0 if stage=='text' else 100000
                training_stages=phase.get('training_stages',[stage])
                rollout_stage=training_stages[(update-1)%len(training_stages)]
                if task_api:task_api.validate_training_stage(rollout_stage)
                episodes,rollout_seconds=rollout(rollout_stage,[[] for _ in range(cfg['episodes_per_update'])],
                                                protocol['seed']+phase_offset+update*1000)
                adv=advantages([[r['reward'] for r in e['rows']] for e in episodes])
                samples=[]
                for i,ep in enumerate(episodes):
                    for t,r in enumerate(ep['rows']):r['advantage']=adv[i][t];samples.append(r)
                policy.eval();old=[];sampling_errors=[]
                with torch.no_grad():
                    for start in range(0,len(samples),cfg['microbatch']):
                        batch=samples[start:start+cfg['microbatch']]
                        for r,lp in zip(batch,stats(batch)):
                            old.append(lp.detach())
                            sampling_errors.extend(abs(a-b) for a,b in zip(lp.cpu().tolist(),r['sampling_logprobs']))
                assert max(sampling_errors)<1.,'Sampling/teacher probability mismatch exceeds1nat; stopped.'
                zero_adv=all(r['advantage']==0 for r in samples)
                epoch_rows=[];policy.train()
                if not zero_adv:
                    for epoch in range(cfg['epochs']):
                        check_time();optimizer.zero_grad(set_to_none=True);actor_sum=0.
                        for start in range(0,len(samples),cfg['microbatch']):
                            batch=samples[start:start+cfg['microbatch']]
                            lps=stats(batch);loss=0.
                            for j,(r,lp) in enumerate(zip(batch,lps)):
                                ratio=(lp-old[start+j]).exp();a=r['advantage']
                                loss=loss-torch.minimum(ratio*a,ratio.clamp(1-cfg['clip'],1+cfg['clip'])*a).sum()/len(samples)
                            scaler.scale(loss).backward();actor_sum+=float(loss.detach())
                        scaler.unscale_(optimizer)
                        norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True))
                        scaler.step(optimizer);scaler.update()
                        epoch_rows.append(dict(epoch=epoch+1,actor_loss=actor_sum,gradient_norm=norm,gradient_scale=scaler.get_scale()))
                policy.eval();deltas=[];kl=[];clipped=[]
                with torch.no_grad():
                    for start in range(0,len(samples),cfg['microbatch']):
                        batch=samples[start:start+cfg['microbatch']]
                        for j,(r,lp) in enumerate(zip(batch,stats(batch))):
                            diff=lp-old[start+j];ratio=diff.exp()
                            r['old_logprobs']=old[start+j].cpu().tolist();r['new_logprobs']=lp.cpu().tolist()
                            deltas.append(float(r['advantage']*diff.sum()))
                            kl.append(float((ratio-1-diff).mean()));clipped.append(float(((ratio<.8)|(ratio>1.2)).float().mean()))
                row=dict(phase=name,stage=rollout_stage,update=update,episodes=episodes,zero_advantage=zero_adv,
                         optimizer_steps=len(epoch_rows),epoch_diagnostics=epoch_rows,
                         mean_episode_reward=mean(sum(r['reward'] for r in e['rows']) for e in episodes),
                         mean_coverage=mean(e[metric_key] for e in episodes),
                         validity=mean(e['validity_rate'] for e in episodes),
                         response_tokens=sum(r['response_tokens'] for r in samples),
                         rollout_seconds=rollout_seconds,seconds=monotonic()-tick,
                         mean_sampling_teacher_abs_delta=mean(sampling_errors),max_sampling_teacher_abs_delta=max(sampling_errors),
                         approximate_kl=mean(kl),clip_fraction=mean(clipped),advantage_logprob_alignment=mean(deltas),
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                updates.append(row)
                temp=root/f'{name}_latest.tmp'
                torch.save(dict(protocol=protocol,phase_initial_hash=phase_initial_hash,
                                adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(policy).items()},
                                optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),updates=updates),temp)
                temp.replace(latest);publish({'kind':'update','phase':name,'row':row})
                print(f"STRING TRAIN {name} {update}/{phase['updates']}: reward={row['mean_episode_reward']:.2f} coverage={row['mean_coverage']:.2f}/20 valid={row['validity']:.3f} steps={row['optimizer_steps']} sec={row['seconds']:.1f} memory={row['peak_reserved_gib']:.2f}GiB prob_gap_max={row['max_sampling_teacher_abs_delta']:.3f}",flush=True)
                del samples,old,episodes;gc.collect();torch.cuda.empty_cache()
                if update in checkpoints:
                    save_adapter(name,update);phase_evaluation(phase,update)
            summary['phases'][name]=dict(updates=len(updates),phase_initial_hash=phase_initial_hash,
                                       final_hash=fingerprint(get_peft_model_state_dict(policy)))
            del optimizer
        summary['status']='complete'
    except WindowEnded:
        summary['status']='partial: reached original authorized pilot deadline'
    summary['elapsed_seconds']=monotonic()-begun_all
    (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
    publish({'kind':'finished','status':summary['status']})
    return summary
