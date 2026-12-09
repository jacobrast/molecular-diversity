"""Instrumented single-action PPO and GAPO-style catalogue updates."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from molrl.catalogue import BANDIT_ARMS, DIVERSITY_ARMS, LETTERS, distribution_metrics, group_rewards, sample_actions


def fingerprint(state):
    h=sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode()); h.update(value.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def compute_advantages(rewards, values, estimator):
    from molrl.policy_math import standardize
    if estimator == 'ppo':
        return standardize(rewards-values[:,None])
    return standardize(rewards,dim=1)


def clipped_actor_loss(new_logp, old_logp, advantages, clip=.2):
    import torch
    ratio=(new_logp-old_logp).exp()
    return -torch.minimum(ratio*advantages,ratio.clamp(1-clip,1+clip)*advantages).mean()


def grad_norm(grads):
    return sum(float(g.detach().float().square().sum()) for g in grads if g is not None)**.5


def train(label, protocol, checkpoint_path, destination, publish):
    import gc
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root=Path(destination); root.mkdir(parents=True,exist_ok=True)
    cfg=protocol['settings']; train_seed=protocol['training_seeds'][label]
    torch.manual_seed(train_seed)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint_path,local_files_only=True)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    token_ids=[]
    for letter in LETTERS:
        tokens=tokenizer.encode(letter,add_special_tokens=False)
        assert len(tokens)==1 and tokenizer.decode(tokens)==letter, (letter,tokens)
        token_ids.append(tokens[0])
    base=AutoModelForCausalLM.from_pretrained(checkpoint_path,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda'})
    policy=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=cfg['rank'],lora_alpha=cfg['alpha'],
                                        lora_dropout=cfg['dropout'],target_modules=['q_proj','v_proj']))
    policy.eval()
    head=torch.nn.Linear(base.config.hidden_size,1,device='cuda',dtype=torch.float32)
    initial_adapter={k:v.detach().clone() for k,v in get_peft_model_state_dict(policy).items()}
    initial_head={k:v.detach().clone() for k,v in head.state_dict().items()}
    initial_hash=fingerprint(initial_adapter); head_hash=fingerprint(initial_head)
    actor_params=[p for p in policy.parameters() if p.requires_grad]
    head_params=list(head.parameters())
    all_contexts=protocol['train_contexts']+protocol['evaluation_contexts']+protocol['bandit_contexts']
    encoded={}
    for context in all_contexts:
        rendered=tokenizer.apply_chat_template([{'role':'user','content':context['prompt']}],tokenize=False,
                                               add_generation_prompt=True,enable_thinking=False)
        encoded[context['id']]=dict(rendered_prompt=rendered,token_ids=tokenizer.encode(rendered,add_special_tokens=False))
    id_tensor=torch.tensor(token_ids,device='cuda')

    def stats(contexts, critic=False):
        features=tokenizer.pad([{'input_ids':encoded[c['id']]['token_ids']} for c in contexts],return_tensors='pt').to('cuda')
        attn=features['attention_mask']
        hidden=policy.get_base_model().model(input_ids=features['input_ids'],attention_mask=attn,
            position_ids=(attn.long().cumsum(-1)-1).masked_fill(attn==0,1),use_cache=False).last_hidden_state[:,-1]
        logits=policy.get_base_model().lm_head(hidden).float()
        chosen=logits.index_select(1,id_tensor)
        logp=F.log_softmax(chosen,dim=-1)
        allowed_mass=(chosen.logsumexp(-1)-logits.logsumexp(-1)).exp()
        values=head(hidden.float()).squeeze(-1) if critic else None
        return logp,values,allowed_mass

    def measure(contexts, critic=False):
        lp,v,m=[],[],[]
        with torch.no_grad():
            for start in range(0,len(contexts),cfg['microbatch_contexts']):
                a,b,c=stats(contexts[start:start+cfg['microbatch_contexts']],critic)
                lp.append(a);m.append(c)
                if b is not None:v.append(b)
        return torch.cat(lp),torch.cat(v) if v else None,torch.cat(m)

    with policy.disable_adapter():
        reference={}
        for split in ('train_contexts','evaluation_contexts','bandit_contexts'):
            lp,_,_=measure(protocol[split])
            reference.update({c['id']:x.detach().clone() for c,x in zip(protocol[split],lp)})
    checkpoint_rows=[]

    def evaluate(arm,update,is_bandit):
        ctx=protocol['bandit_contexts'] if is_bandit else protocol['evaluation_contexts']
        lp,_,mass=measure(ctx)
        rows=[]
        for ci,context in enumerate(ctx):
            probs=lp[ci].exp().double().cpu().tolist();probs=[p/sum(probs) for p in probs]
            point=dict(arm=arm,update=update,context_id=context['id'],probabilities=probs,
                       by_scaffold={e['scaffold']:probs[i] for i,e in enumerate(context['entries'])},
                       allowed_letter_probability_unmasked=float(mass[ci]),target_probability=probs[3],
                       **distribution_metrics(probs))
            episodes=[]
            for episode in range(protocol['evaluation']['episodes_per_context']):
                seed=protocol['evaluation']['common_seed']+ci*100000+episode
                actions=sample_actions(probs,seed,20)
                episodes.append(dict(episode=episode,seed=seed,actions=actions,
                                     raw_outputs=[LETTERS[a] for a in actions],
                                     scaffolds=[context['entries'][a]['scaffold'] for a in actions],
                                     unique_scaffolds=len(set(actions)),unique_molecules=len(set(actions)),attempts=20))
            point['episodes']=episodes
            point['sampled_mean_coverage_at_20']=mean(e['unique_scaffolds'] for e in episodes)
            rows.append(point)
        checkpoint_rows.extend(rows)
        publish({'kind':'checkpoint','arm':arm,'update':update,'rows':rows})
        print(f"EVAL {label} {arm} {update}: coverage={mean(x['expected_coverage_at_20'] for x in rows):.3f}, entropy={mean(x['entropy_nats'] for x in rows):.3f}, target={mean(x['target_probability'] for x in rows):.3f}",flush=True)

    summary=dict(model=protocol['model'],revision=protocol['revision'],seed_label=label,seed=train_seed,
                 settings=cfg,initialization={'adapter_sha256':initial_hash,'head_sha256':head_hash},
                 letter_token_ids=token_ids,encoded_contexts=encoded,arms={})
    publish({'kind':'initialization','data':{k:v for k,v in summary.items() if k!='arms'}})
    start_time=monotonic()
    for arm in BANDIT_ARMS+DIVERSITY_ARMS:
        is_bandit=arm.endswith('bandit'); estimator='gapo' if arm.startswith('gapo') else 'ppo'
        reward_kind='bandit' if is_bandit else 'frequency' if arm.endswith('frequency') else 'first_seen'
        ctx=protocol['bandit_contexts'] if is_bandit else protocol['train_contexts']
        n=cfg['bandit_group_size'] if is_bandit else cfg['group_size']
        set_peft_model_state_dict(policy,initial_adapter); head.load_state_dict(initial_head)
        assert fingerprint(get_peft_model_state_dict(policy))==initial_hash and fingerprint(head.state_dict())==head_hash
        params=actor_params+head_params if estimator=='ppo' else actor_params
        optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['adamw_weight_decay'])
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        updates=[]; evaluate(arm,0,is_bandit)
        for update in range(1,cfg['updates']+1):
            begun=monotonic()
            old_lp,old_values,_=measure(ctx,critic=estimator=='ppo')
            probability=old_lp.exp().double().cpu().tolist()
            seeds=[train_seed+update*10000+ci for ci in range(len(ctx))]
            actions=[sample_actions(p,seed,n) for p,seed in zip(probability,seeds)]
            reward_lists=[group_rewards(a,reward_kind) for a in actions]
            rewards=torch.tensor(reward_lists,device='cuda',dtype=torch.float32)
            values=old_values if old_values is not None else torch.zeros(len(ctx),device='cuda')
            advantages=compute_advantages(rewards,values,estimator)
            action_tensor=torch.tensor(actions,device='cuda')
            old_selected=old_lp.gather(1,action_tensor)
            step_rows=[]
            for epoch in range(cfg['epochs']):
                optimizer.zero_grad(set_to_none=True)
                actor_grads=[torch.zeros_like(p) for p in actor_params] if epoch==0 else None
                critic_grads=[torch.zeros_like(p) for p in params] if epoch==0 and estimator=='ppo' else None
                actor_loss_sum=value_loss_sum=0.0
                for offset in range(0,len(ctx),cfg['microbatch_contexts']):
                    end=min(offset+cfg['microbatch_contexts'],len(ctx))
                    lp,new_values,_=stats(ctx[offset:end],critic=estimator=='ppo')
                    selected=lp.gather(1,action_tensor[offset:end])
                    scale=(end-offset)/len(ctx)
                    actor_loss=clipped_actor_loss(selected,old_selected[offset:end],advantages[offset:end],cfg['clip_range'])*scale
                    value_loss=.5*(new_values[:,None]-rewards[offset:end]).square().mean()*scale if estimator=='ppo' else None
                    if epoch==0:
                        gs=torch.autograd.grad(actor_loss,actor_params,retain_graph=True,allow_unused=True)
                        for accum,g in zip(actor_grads,gs):
                            if g is not None:accum.add_(g.detach())
                        if value_loss is not None:
                            gs=torch.autograd.grad(cfg['value_coefficient']*value_loss,params,retain_graph=True,allow_unused=True)
                            for accum,g in zip(critic_grads,gs):
                                if g is not None:accum.add_(g.detach())
                    loss=actor_loss+(cfg['value_coefficient']*value_loss if value_loss is not None else 0)
                    assert torch.isfinite(loss)
                    loss.backward()
                    actor_loss_sum+=float(actor_loss.detach())
                    if value_loss is not None:value_loss_sum+=float(value_loss.detach())
                preclip=float(torch.nn.utils.clip_grad_norm_(params,cfg['global_grad_clip'],error_if_nonfinite=True))
                row=dict(epoch=epoch+1,actor_loss=actor_loss_sum,value_loss=value_loss_sum,
                         combined_gradient_norm_preclip=preclip,global_clip_scale=min(1,cfg['global_grad_clip']/max(preclip,1e-12)))
                if epoch==0:
                    row['actor_gradient_norm']=grad_norm(actor_grads)
                    row['critic_gradient_norm_on_adapter']=grad_norm(critic_grads[:len(actor_params)]) if critic_grads is not None else 0.0
                    row['critic_gradient_norm_on_head']=grad_norm(critic_grads[len(actor_params):]) if critic_grads is not None else 0.0
                    del actor_grads,critic_grads
                optimizer.step();step_rows.append(row)
            new_lp,new_values,_=measure(ctx,critic=estimator=='ppo')
            new_selected=new_lp.gather(1,action_tensor)
            ratio=(new_selected-old_selected).exp()
            reference_lp=torch.stack([reference[c['id']] for c in ctx])
            row=dict(update=update,estimator=estimator,reward_kind=reward_kind,
                     samples=len(ctx)*n,group_size=n,seconds=monotonic()-begun,
                     mean_reward=float(rewards.mean()),zero_reward_variance_groups=int((rewards.std(1,unbiased=False)<1e-6).sum()),
                     policy_kl_to_old=float((new_lp.exp()*(new_lp-old_lp)).sum(1).mean()),
                     policy_kl_to_base=float((new_lp.exp()*(new_lp-reference_lp)).sum(1).mean()),
                     entropy_nats=float(-(new_lp.exp()*new_lp).sum(1).mean()),
                     ppo_clip_fraction=float(((ratio<1-cfg['clip_range'])|(ratio>1+cfg['clip_range'])).float().mean()),
                     advantage_delta_logprob_alignment=float((advantages*(new_selected-old_selected)).mean()),
                     positive_reward_positive_advantage_fraction=float((advantages[rewards>0]>0).float().mean()) if (rewards>0).any() else None,
                     old_value_mean=float(values.mean()),old_value_std=float(values.std(unbiased=False)),
                     value_mse_before=float((values[:,None]-rewards).square().mean()) if estimator=='ppo' else None,
                     value_mse_after=float((new_values[:,None]-rewards).square().mean()) if estimator=='ppo' else None,
                     epoch_diagnostics=step_rows,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                     groups=[])
            for ci,context in enumerate(ctx):
                row['groups'].append(dict(context_id=context['id'],seed=seeds[ci],actions=actions[ci],
                    raw_outputs=[LETTERS[a] for a in actions[ci]],rewards=reward_lists[ci],
                    advantages=advantages[ci].cpu().tolist(),old_value=float(values[ci]),
                    old_probabilities=old_lp[ci].exp().cpu().tolist(),new_probabilities=new_lp[ci].exp().cpu().tolist(),
                    old_selected_logprobs=old_selected[ci].cpu().tolist(),new_selected_logprobs=new_selected[ci].cpu().tolist()))
            updates.append(row)
            (root/f'{arm}_updates.json').write_text(json.dumps(updates,allow_nan=False)+'\n')
            publish({'kind':'update','arm':arm,'row':row})
            print(f"TRAIN {label} {arm} {update}/32 reward={row['mean_reward']:.3f} KL={row['policy_kl_to_base']:.4f} entropy={row['entropy_nats']:.3f} actor_grad={step_rows[0]['actor_gradient_norm']:.3f} critic_adapter_grad={step_rows[0]['critic_gradient_norm_on_adapter']:.3f}",flush=True)
            if update in protocol['checkpoints']:evaluate(arm,update,is_bandit)
        folder=root/'adapters'/arm;folder.mkdir(parents=True,exist_ok=True)
        policy.peft_config['default'].base_model_name_or_path=protocol['model']
        policy.peft_config['default'].revision=protocol['revision']
        policy.save_pretrained(folder,safe_serialization=True)
        if estimator=='ppo':torch.save(head.state_dict(),folder/'value_head.pt')
        delta=max(float((v-initial_adapter[k]).abs().max()) for k,v in get_peft_model_state_dict(policy).items())
        summary['arms'][arm]=dict(estimator=estimator,reward=reward_kind,updates=updates,lora_max_abs_delta=delta,
                                  initialization_adapter_sha256=initial_hash,initialization_head_sha256=head_hash,
                                  adapter_sha256=fingerprint(get_peft_model_state_dict(policy)),
                                  samples=sum(r['samples'] for r in updates),elapsed_update_seconds=sum(r['seconds'] for r in updates))
        summary['checkpoints']=checkpoint_rows
        (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
        publish({'kind':'adapter','arm':arm,'files':{p.name:p.read_bytes() for p in folder.iterdir() if p.suffix in {'.json','.safetensors','.pt'}}})
        del optimizer;gc.collect();torch.cuda.empty_cache()
    summary['elapsed_seconds']=monotonic()-start_time
    summary['gpu']=torch.cuda.get_device_name()
    (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')
    publish({'kind':'summary','text':(root/'training_summary.json').read_text()})
    return summary
