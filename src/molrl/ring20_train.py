"""RL over a valid ring grammar; syntax is constrained, diversity is learned or sampled."""

from datetime import datetime,timezone,timedelta
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from molrl.ring_grammar import RingGrammar,CHARS
from molrl.novelty20 import parse_episode
from molrl.policy_math import standardize


class WindowEnded(Exception):pass


def masked_mixture(logits,mask,epsilon):
    import torch
    assert 0<=epsilon<=1 and bool(mask.any(-1).all())
    p=torch.softmax(logits.masked_fill(~mask,-1e9),-1)
    p=(1-epsilon)*p+epsilon*mask.float()/mask.sum(-1,keepdim=True)
    lp=p.clamp_min(1e-30).log()
    return p,lp,-(p*lp).sum(-1)


def run(label,protocol,model_path,destination,publish):
    import gc
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from rdkit import rdBase
    root=Path(destination);root.mkdir(parents=True,exist_ok=True)
    cfg=protocol['settings'];deadline=datetime.fromisoformat(protocol['deadline_utc'])
    def check_time():
        if datetime.now(timezone.utc)>=deadline-timedelta(seconds=30):raise WindowEnded()
    check_time();seed=protocol['training_seeds'][label];torch.manual_seed(seed)
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    vocab=[]
    for char in CHARS:
        ids=tok.encode(char,add_special_tokens=False)
        assert len(ids)==1 and tok.decode(ids)==char,(char,ids)
        vocab.append(ids[0])
    base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,device_map={'':'cuda'})
    assert getattr(base.config,'attention_dropout',0.)==0.
    policy=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=cfg['rank'],lora_alpha=cfg['alpha'],lora_dropout=0.,target_modules=['q_proj','v_proj']))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});policy.enable_input_require_grads();policy.eval()
    initial={k:v.detach().clone() for k,v in get_peft_model_state_dict(policy).items()}
    params=[p for p in policy.parameters() if p.requires_grad]
    char_ids=torch.tensor(vocab,device='cuda');initial_hash=sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for _,v in sorted(initial.items()))).hexdigest()
    rendered={}
    for prompt in [protocol['train_prompt'],protocol['evaluation_prompt']]:
        text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        rendered[prompt]=(text,tok(text,add_special_tokens=False,return_tensors='pt').input_ids.to('cuda'))

    def selected_logits(hidden):
        return F.linear(hidden.float(),policy.get_base_model().lm_head.weight.index_select(0,char_ids).float())

    def generate(prompt,sample_seed,epsilon):
        check_time();torch.manual_seed(sample_seed);policy.eval()
        text,inputs=rendered[prompt]
        g=RingGrammar(lines=20,minimum=3,maximum=10)
        actions=[];masks=[];sampled_lps=[];raw=''
        begun=monotonic()
        with torch.no_grad():
            out=policy.get_base_model().model(input_ids=inputs,use_cache=True)
            past=out.past_key_values;hidden=out.last_hidden_state[:,-1]
            while not g.done:
                allowed=g.allowed();mask=torch.zeros((1,6),device='cuda',dtype=torch.bool);mask[:,allowed]=True
                p,lp,_=masked_mixture(selected_logits(hidden),mask,epsilon)
                choice=int(torch.multinomial(p,1)) if len(allowed)>1 else allowed[0]
                actions.append(choice);masks.append(allowed);sampled_lps.append(float(lp[0,choice]))
                raw+=g.step(choice)
                if not g.done:
                    out=policy.get_base_model().model(input_ids=char_ids[choice].reshape(1,1),past_key_values=past,use_cache=True)
                    past=out.past_key_values;hidden=out.last_hidden_state[:,-1]
            response=char_ids[torch.tensor(actions,device='cuda')].reshape(1,-1)
            ids=torch.cat([inputs,response],1)
        with rdBase.BlockLogs():parsed=parse_episode(raw)
        assert parsed['valid_count']==20
        row=dict(prompt=prompt,rendered_prompt=text,seed=sample_seed,epsilon=epsilon,character_actions=actions,
                 allowed_indices=masks,sampling_logprobs=sampled_lps,response_tokens=len(actions),generation_seconds=monotonic()-begun,**parsed)
        return row,ids,inputs.shape[1]

    def stats(ids,plen,row,epsilon):
        hidden=policy.get_base_model().model(input_ids=ids,use_cache=False).last_hidden_state[:,plen-1:-1]
        logits=selected_logits(hidden)
        mask=torch.zeros_like(logits,dtype=torch.bool)
        for i,allowed in enumerate(row['allowed_indices']):mask[0,i,allowed]=True
        p,lp,ent=masked_mixture(logits,mask,epsilon)
        acts=torch.tensor(row['character_actions'],device='cuda').reshape(1,-1)
        choices=torch.tensor([len(x)>1 for x in row['allowed_indices']],device='cuda').reshape(1,-1)
        return lp.gather(-1,acts[:,:,None]).squeeze(-1),ent,choices

    summary=dict(model=protocol['model'],revision=protocol['revision'],seed=seed,seed_label=label,settings=cfg,
                 initial_hash=initial_hash,vocabulary_token_ids=vocab,arms={},evaluations=[],status='running')
    start=monotonic()
    def evaluate(arm,update):
        rows=[]
        for epsilon in protocol['evaluation']['modes']:
            for ep in range(protocol['evaluation']['episodes_per_mode']):
                check_time()
                cache=root/'evaluation_cache'/arm/f'update-{update:02d}-eps-{epsilon}-ep-{ep}.json'
                if cache.exists():row=json.loads(cache.read_text())
                else:
                    row,_,_=generate(protocol['evaluation_prompt'],protocol['evaluation']['base_seed']+ep,epsilon)
                    row.update(arm=arm,update=update,episode=ep)
                    cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(row)+'\n')
                rows.append(row)
            print(f"RING EVAL {label} {arm} {update} eps={epsilon}: scaffolds={mean(r['valid_scaffolds'] for r in rows if r['epsilon']==epsilon):.2f}",flush=True)
        publish({'kind':'evaluation','arm':arm,'update':update,'episodes':rows})
        return rows
    try:
        evaluate('pretrained',0)
        for arm in protocol['arms']:
            set_peft_model_state_dict(policy,initial)
            optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate']);updates=[]
            latest=root/f'{arm}_latest.pt'
            if latest.exists():
                saved=torch.load(latest,map_location='cpu',weights_only=False);assert saved['initial_hash']==initial_hash
                set_peft_model_state_dict(policy,saved['adapter']);optimizer.load_state_dict(saved['optimizer']);updates=saved['updates'];del saved
            for update in range(len(updates)+1,cfg['updates']+1):
                check_time();begun=monotonic()
                group=[generate(protocol['train_prompt'],seed+update*1000+i,cfg['exploration_epsilon']) for i in range(cfg['group_size'])]
                r=torch.tensor([x[0]['valid_scaffolds']/20 if arm=='scaffold_reward' else 0. for x in group],device='cuda')
                a=standardize(r)
                old=[torch.tensor(x[0]['sampling_logprobs'],device='cuda').reshape(1,-1) for x in group]
                epoch_rows=[];policy.train()
                for epoch in range(cfg['epochs']):
                    optimizer.zero_grad(set_to_none=True);actor_sum=ent_sum=0.
                    for i,(row,ids,plen) in enumerate(group):
                        lp,ent,choice=stats(ids,plen,row,cfg['exploration_epsilon'])
                        ratio=(lp[choice]-old[i][choice]).exp()
                        loss_actor=-torch.minimum(ratio*a[i],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*a[i]).mean()/len(group)
                        loss_ent=-cfg['entropy_coefficient']*ent[choice].mean()/len(group)
                        (loss_actor+loss_ent).backward();actor_sum+=float(loss_actor.detach());ent_sum+=float(loss_ent.detach())
                    norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True));optimizer.step()
                    epoch_rows.append(dict(epoch=epoch+1,policy_loss=actor_sum,entropy_loss=ent_sum,gradient_norm=norm))
                policy.eval();samples=[]
                with torch.no_grad():
                    for i,(row,ids,plen) in enumerate(group):
                        lp,ent,choice=stats(ids,plen,row,cfg['exploration_epsilon'])
                        samples.append(dict(**row,reward=float(r[i]),advantage=float(a[i]),
                                            new_logprobs=lp[0].cpu().tolist(),choice_entropy=float(ent[choice].mean()),
                                            advantage_delta_logprob=float(a[i]*(lp[choice]-old[i][choice]).mean())))
                row=dict(update=update,arm=arm,mean_reward=float(r.mean()),zero_variance=bool(r.max()==r.min()),samples=samples,
                         mean_scaffolds=mean(x['valid_scaffolds'] for x in samples),mean_entropy=mean(x['choice_entropy'] for x in samples),
                         epoch_diagnostics=epoch_rows,seconds=monotonic()-begun,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                updates.append(row)
                temp=root/f'{arm}_latest.tmp'
                torch.save(dict(initial_hash=initial_hash,adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(policy).items()},optimizer=optimizer.state_dict(),updates=updates),temp)
                temp.replace(latest);publish({'kind':'update','arm':arm,'row':row})
                print(f"RING TRAIN {label} {arm} {update}/{cfg['updates']}: scaffolds={row['mean_scaffolds']:.2f} entropy={row['mean_entropy']:.3f} seconds={row['seconds']:.1f}",flush=True)
                del group;gc.collect();torch.cuda.empty_cache()
                if update in protocol['checkpoints']:
                    folder=root/'adapters'/arm/f'update-{update:02d}';folder.mkdir(parents=True,exist_ok=True)
                    policy.peft_config['default'].base_model_name_or_path=protocol['model'];policy.peft_config['default'].revision=protocol['revision']
                    policy.save_pretrained(folder,safe_serialization=True);evaluate(arm,update)
            summary['arms'][arm]=dict(updates=updates)
            del optimizer
        summary['status']='complete'
    except WindowEnded:summary['status']='stopped at authorized deadline'
    summary['evaluations']=[json.loads(p.read_text()) for p in sorted((root/'evaluation_cache').rglob('*.json'))]
    summary['elapsed_seconds']=monotonic()-start;summary['gpu']=torch.cuda.get_device_name()
    (root/'training_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n');publish({'kind':'complete','status':summary['status']})
    return summary
