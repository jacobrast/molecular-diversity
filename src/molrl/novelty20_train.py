"""Clipped group-relative episode-reward RL for 20-line core proposals."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from molrl.novelty20 import ARMS, parse_episode, reward
from molrl.policy_math import standardize


def fingerprint(state):
    h=sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def run(label,protocol,model_path,destination,publish):
    import gc
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig
    from rdkit import rdBase

    root=Path(destination);root.mkdir(parents=True,exist_ok=True)
    cfg=protocol['settings'];seed=protocol['training_seeds'][label]
    torch.manual_seed(seed)
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda'})
    policy=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'],lora_dropout=0.,target_modules=['q_proj','v_proj']))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.enable_input_require_grads()
    assert getattr(base.config,'attention_dropout',0.)==0.
    policy.eval()
    initial={k:v.detach().clone() for k,v in get_peft_model_state_dict(policy).items()}
    initial_hash=fingerprint(initial)
    params=[p for p in policy.parameters() if p.requires_grad]
    eos=base.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    eos_tensor=torch.tensor(eos,device='cuda')
    generation=GenerationConfig(max_new_tokens=cfg['max_new_tokens'],do_sample=True,temperature=1.,top_p=1.,top_k=0,
                                eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
    rendered={}
    for prompt in protocol['train_prompts']+protocol['evaluation_prompts']:
        text=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        rendered[prompt]=(text,tokenizer(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda'))

    def stats(ids,prompt_length,entropy=False):
        hidden=policy.get_base_model().model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state[:,prompt_length-1:-1]
        labels=ids[:,prompt_length:]
        lps=[];ents=[]
        for start in range(0,hidden.shape[1],cfg['projection_chunk']):
            logits=policy.get_base_model().lm_head(hidden[:,start:start+cfg['projection_chunk']]).float()
            lp=F.log_softmax(logits,-1)
            lps.append(lp.gather(-1,labels[:,start:start+cfg['projection_chunk'],None]).squeeze(-1))
            if entropy:ents.append(-(lp.exp()*lp).sum(-1))
        return torch.cat(lps,1),torch.cat(ents,1) if ents else None

    def generate(prompt,sample_seed,training=False):
        policy.eval();torch.manual_seed(sample_seed)
        text,inputs=rendered[prompt]
        begun=monotonic()
        with torch.no_grad():
            ids=policy.generate(inputs,attention_mask=torch.ones_like(inputs),generation_config=generation,use_model_defaults=False,use_cache=True)
        tokens=ids[:,inputs.shape[1]:]
        eos_mask=torch.isin(tokens,eos_tensor)
        active=(eos_mask.cumsum(1)-eos_mask.long())==0
        length=int(active.sum())
        ids=ids[:,:inputs.shape[1]+length].clone()
        raw=tokenizer.decode(ids[0,inputs.shape[1]:],skip_special_tokens=True)
        with rdBase.BlockLogs():parsed=parse_episode(raw)
        row=dict(prompt=prompt,rendered_prompt=text,seed=sample_seed,prompt_tokens=inputs.shape[1],
                 response_token_ids=ids[0,inputs.shape[1]:].cpu().tolist(),response_tokens=length,
                 truncated=not bool(torch.isin(ids[0,-1],eos_tensor)),generation_seconds=monotonic()-begun,**parsed)
        if training:
            with torch.no_grad():
                old,_=stats(ids,inputs.shape[1])
                with policy.disable_adapter():ref,_=stats(ids,inputs.shape[1])
            return row,ids,inputs.shape[1],old,ref
        return row

    def evaluate(arm,update):
        cache=root/'evaluation_cache'/arm/f'update-{update:02d}.jsonl'
        cache.parent.mkdir(parents=True,exist_ok=True)
        rows=[json.loads(line) for line in cache.read_text().splitlines()] if cache.exists() else []
        by_key={(r['prompt_index'],r['episode']):r for r in rows}
        rows=[]
        for pi,prompt in enumerate(protocol['evaluation_prompts']):
            for ep in range(protocol['evaluation_episodes_per_prompt']):
                r=by_key.get((pi,ep))
                if r is None:
                    r=generate(prompt,protocol['evaluation_seed']+pi*10000+ep)
                    r.update(arm=arm,update=update,prompt_index=pi,episode=ep)
                    with cache.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
                rows.append(r)
        publish({'kind':'evaluation','arm':arm,'update':update,'episodes':rows})
        print(f"EVAL {label} {arm} {update}: scaffolds={mean(r['valid_scaffolds'] for r in rows):.2f}, raw={mean(r['raw_distinct'] for r in rows):.2f}, valid={sum(r['valid_count'] for r in rows)/(20*len(rows)):.3f}, full20={sum(r['all_twenty_distinct_scaffolds'] for r in rows)}/{len(rows)}",flush=True)
        return rows

    summary=dict(model=protocol['model'],revision=protocol['revision'],seed_label=label,training_seed=seed,settings=cfg,
                 initialization_sha256=initial_hash,arms={},evaluations=[])
    begun_all=monotonic()
    summary['evaluations'].extend(evaluate('pretrained',0))
    first_trace=None
    for arm in ARMS:
        set_peft_model_state_dict(policy,initial)
        assert fingerprint(get_peft_model_state_dict(policy))==initial_hash
        optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'])
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        updates=[]
        latest=root/f'{arm}_latest.pt'
        if latest.exists():
            saved=torch.load(latest,map_location='cpu',weights_only=False)
            assert saved['settings']==cfg and saved['initialization_sha256']==initial_hash
            set_peft_model_state_dict(policy,saved['adapter']);optimizer.load_state_dict(saved['optimizer'])
            updates=saved['updates'];del saved
            saved_trace=sha256(json.dumps([r['raw_output'] for r in updates[0]['samples']]).encode()).hexdigest()
            if first_trace is None:first_trace=saved_trace
            else:assert first_trace==saved_trace
            print(f'RESUMING {label} {arm} after {len(updates)} updates',flush=True)
            if len(updates) in protocol['checkpoints']:
                summary['evaluations'].extend(evaluate(arm,len(updates)))
        for update in range(len(updates)+1,cfg['updates']+1):
            begun=monotonic()
            prompt=protocol['train_prompts'][(update-1)%len(protocol['train_prompts'])]
            group=[generate(prompt,seed+update*1000+i,training=True) for i in range(cfg['group_size'])]
            rewards=torch.tensor([reward(row,arm) for row,*_ in group],device='cuda')
            advantages=standardize(rewards)
            if update==1:
                trace=sha256(json.dumps([g[0]['raw_output'] for g in group]).encode()).hexdigest()
                if first_trace is None:first_trace=trace
                else:assert trace==first_trace,'Initial rollout mismatch across reward arms; stopped.'
            epoch_rows=[]
            policy.train()
            for epoch in range(cfg['epochs']):
                optimizer.zero_grad(set_to_none=True)
                actor_total=entropy_total=0.
                for i,(_,ids,prompt_len,old,_) in enumerate(group):
                    lp,ent=stats(ids,prompt_len,entropy=True)
                    ratio=(lp-old).exp()
                    objective=torch.minimum(ratio*advantages[i],ratio.clamp(1-cfg['clip_range'],1+cfg['clip_range'])*advantages[i]).mean()
                    actor=-objective/len(group)
                    ent_loss=-cfg['entropy_coefficient']*ent.mean()/len(group)
                    loss=actor+ent_loss
                    assert torch.isfinite(loss)
                    loss.backward()
                    actor_total+=float(actor.detach());entropy_total+=float(ent_loss.detach())
                    del lp,ent,ratio,loss,actor,ent_loss,objective
                norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True))
                optimizer.step()
                epoch_rows.append(dict(epoch=epoch+1,policy_loss=actor_total,entropy_loss=entropy_total,gradient_norm_preclip=norm))
            policy.eval()
            entropies=[];clip_fracs=[];kls=[];align=[];samples=[]
            with torch.no_grad():
                for i,(row,ids,plen,old,ref) in enumerate(group):
                    new,ent=stats(ids,plen,entropy=True)
                    ratio=(new-old).exp()
                    entropies.append(float(ent.mean()))
                    clip_fracs.append(float(((ratio<1-cfg['clip_range'])|(ratio>1+cfg['clip_range'])).float().mean()))
                    kls.append(float(((ratio-1)-(new-old)).mean()))
                    align.append(float(advantages[i]*(new-old).mean()))
                    samples.append(dict(**row,episode_reward=float(rewards[i]),episode_advantage=float(advantages[i]),
                                        old_logprobs=old[0].cpu().tolist(),new_logprobs=new[0].cpu().tolist(),
                                        reference_logprobs=ref[0].cpu().tolist(),
                                        sampled_log_ratio_to_base=float((new-ref).mean())))
            row=dict(update=update,arm=arm,prompt_index=(update-1)%len(protocol['train_prompts']),
                     mean_reward=float(rewards.mean()),reward_min=float(rewards.min()),reward_max=float(rewards.max()),
                     zero_reward_variance=bool(rewards.max()==rewards.min()),mean_response_tokens=mean(r['response_tokens'] for r in samples),
                     rollout_generation_seconds=sum(r['generation_seconds'] for r in samples),
                     token_entropy=mean(entropies),clip_fraction=mean(clip_fracs),approx_kl_to_old=mean(kls),
                     advantage_logprob_delta=mean(align),epoch_diagnostics=epoch_rows,
                     peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,seconds=monotonic()-begun,samples=samples)
            updates.append(row)
            (root/f'{arm}_updates.json').write_text(json.dumps(updates,allow_nan=False)+'\n')
            temporary=root/f'{arm}_latest.tmp'
            torch.save(dict(settings=cfg,initialization_sha256=initial_hash,
                            adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(policy).items()},
                            optimizer=optimizer.state_dict(),updates=updates),temporary)
            temporary.replace(latest)
            publish({'kind':'update','arm':arm,'row':row})
            print(f"TRAIN {label} {arm} {update}/{cfg['updates']}: reward={row['mean_reward']:.3f} scaf={mean(s['valid_scaffolds'] for s in samples):.2f} raw={mean(s['raw_distinct'] for s in samples):.2f} tokens={row['mean_response_tokens']:.0f} sec={row['seconds']:.1f} memory={row['peak_reserved_gib']:.2f}GiB",flush=True)
            del group;gc.collect();torch.cuda.empty_cache()
            if update in protocol['checkpoints']:
                path=root/'adapters'/arm/f'update-{update:02d}';path.mkdir(parents=True,exist_ok=True)
                policy.peft_config['default'].base_model_name_or_path=protocol['model'];policy.peft_config['default'].revision=protocol['revision']
                policy.save_pretrained(path,safe_serialization=True)
                summary['evaluations'].extend(evaluate(arm,update))
        summary['arms'][arm]=dict(updates=updates,initialization_sha256=initial_hash,
                                  lora_max_abs_delta=max(float((v-initial[k]).abs().max()) for k,v in get_peft_model_state_dict(policy).items()))
        (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
        publish({'kind':'arm_complete','arm':arm})
        del optimizer;gc.collect();torch.cuda.empty_cache()
    summary['evaluations']=[json.loads(line) for path in sorted((root/'evaluation_cache').rglob('*.jsonl')) for line in path.read_text().splitlines()]
    summary['elapsed_seconds']=monotonic()-begun_all;summary['gpu']=torch.cuda.get_device_name()
    (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
    publish({'kind':'complete'})
    return summary
