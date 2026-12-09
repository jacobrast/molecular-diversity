"""Inference-only sampler with explicit, audited effective decoding settings."""
from datetime import datetime,timezone,timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic


def make_generation_config(settings,eos_token_id,pad_token_id):
    from transformers import GenerationConfig
    if settings['temperature']<=0:raise ValueError('Sampling temperature must be positive.')
    return GenerationConfig(max_new_tokens=settings['max_new_tokens'],do_sample=True,
                            temperature=settings['temperature'],top_p=settings['top_p'],top_k=settings['top_k'],
                            eos_token_id=eos_token_id,pad_token_id=pad_token_id,
                            return_dict_in_generate=True,output_scores=True)


def effective_settings(config):
    return {k:getattr(config,k) for k in ['temperature','top_p','top_k','max_new_tokens','do_sample']}


def run(protocol,model_path,destination,publish,task_api):
    import torch
    from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from molrl.string_curriculum_train import fingerprint
    root=Path(destination);cfg=protocol['settings'];tick=monotonic()
    phase=protocol['phases'][0];assert len(protocol['phases'])==1 and phase['updates']==0
    deadline=datetime.fromisoformat(protocol['deadline_utc'])
    class WindowEnded(Exception):pass
    def check_time():
        if datetime.now(timezone.utc)>=deadline-timedelta(seconds=40):raise WindowEnded()
    torch.manual_seed(protocol['initialization_seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='left'
    base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.float16,device_map={'':'cuda'})
    policy=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=cfg['rank'],lora_alpha=cfg['alpha'],
                                         lora_dropout=0.,target_modules=['q_proj','v_proj']))
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.enable_input_require_grads();policy.eval()
    initial_hash=fingerprint(get_peft_model_state_dict(policy));assert initial_hash==protocol['expected_initial_hash']
    adapter=Path(phase['adapter_path'])/'adapter_model.safetensors'
    assert sha256(adapter.read_bytes()).hexdigest()==phase['adapter_file_sha256']
    set_peft_model_state_dict(policy,load_file(adapter))
    phase_hash=fingerprint(get_peft_model_state_dict(policy))
    eos=base.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    generation=make_generation_config(cfg,eos,tokenizer.pad_token_id)
    actual=effective_settings(generation)
    assert actual==dict(temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=cfg['top_k'],
                        max_new_tokens=cfg['max_new_tokens'],do_sample=True)
    publish(dict(kind='initialization',initial_hash=initial_hash,gpu=torch.cuda.get_device_name(),
                 model=protocol['model'],revision=protocol['revision'],effective_decoding=actual))
    status='complete'
    try:
        for job in phase['evaluation_plan']['0']:
            check_time();stage=job['stage'];spec=task_api.evaluation_spec(stage)
            assert spec['history_conditions']==['empty'] and spec['episodes_per_history_condition']==4
            cache=root/'evaluation'/job['name']/'empty.json'
            if cache.exists():continue
            histories=[[] for _ in range(4)];rows=[[] for _ in range(4)]
            seed=protocol['evaluation_seed']+spec.get('seed_offset',0)
            for attempt in range(20):
                check_time();torch.manual_seed(seed+attempt)
                prompts=[task_api.prompt(stage,h,True) for h in histories]
                rendered=[tokenizer.apply_chat_template([dict(role='user',content=p)],tokenize=False,
                           add_generation_prompt=True,enable_thinking=False) for p in prompts]
                encoded=tokenizer(rendered,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                width=encoded.input_ids.shape[1];started=monotonic()
                with torch.no_grad():out=policy.generate(**encoded,generation_config=generation,use_model_defaults=False,use_cache=True)
                elapsed=monotonic()-started
                for i in range(4):
                    tokens=out.sequences[i,width:].tolist()
                    length=next((j+1 for j,t in enumerate(tokens) if t in eos),len(tokens));tokens=tokens[:length]
                    raw=tokenizer.decode(tokens,skip_special_tokens=True)
                    logprobs=[float(torch.log_softmax(out.scores[j][i].float(),-1)[t]) for j,t in enumerate(tokens)]
                    ids=encoded.input_ids[i][encoded.attention_mask[i].bool()].tolist()
                    row=dict(stage=stage,attempt=attempt+1,batch_index=i,batch_rng_seed=seed+attempt,
                             prompt=prompts[i],rendered_prompt=rendered[i],history_before=list(histories[i]),
                             raw_output=raw,prompt_token_ids=ids,response_token_ids=tokens,prompt_tokens=len(ids),
                             response_tokens=length,sampling_logprobs=logprobs,truncated=tokens[-1] not in eos,
                             batch_generation_seconds=elapsed,effective_decoding=actual,**task_api.score(raw,histories[i],stage))
                    rows[i].append(row);histories[i].append(raw)
                del out,encoded
            episodes=[dict(stage=stage,episode=i,rows=r,condition=job['name'],history_condition='empty',
                           **task_api.episode_summary(r,[])) for i,r in enumerate(rows)]
            cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(episodes,allow_nan=False)+'\n')
            publish(dict(kind='evaluation_commit',condition=job['name'],history_condition='empty',effective_decoding=actual))
            print(f"DECODING EVAL T={actual['temperature']} {job['name']}: "+
                  f"mean={sum(e['new_qualifying_molecules'] for e in episodes)/4:.2f}/20",flush=True)
    except WindowEnded:status='window_exhausted'
    final_hash=fingerprint(get_peft_model_state_dict(policy));assert final_hash==phase_hash
    summary=dict(status=status,model=protocol['model'],revision=protocol['revision'],initial_hash=initial_hash,
                 settings=cfg,effective_decoding=actual,gpu=torch.cuda.get_device_name(),elapsed_seconds=monotonic()-tick,
                 phases={phase['name']:dict(updates=0,phase_initial_hash=phase_hash,final_hash=final_hash)})
    (root/'training_summary.json').write_text(json.dumps(summary)+'\n')
    return summary
