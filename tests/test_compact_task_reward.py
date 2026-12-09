from dataclasses import asdict
from pathlib import Path
from molrl.task_aware_curriculum import TaskAwareAPI
from molrl.tasks import load_tasks


def test_task_only_credits_correct_repeats_with_identical_prompt_and_metrics():
    root=Path(__file__).resolve().parents[1]
    _,tasks=load_tasks(root/'configs/tasks_train.yaml')
    api=TaskAwareAPI(dict(tasks=[asdict(t) for t in tasks],prompt_variant='compact'))
    history=['OCCCCCC'];task='task_dev_mw_logp';novelty='qual_dev_mw_logp'
    assert api.prompt(task,history,False)==api.prompt(novelty,history,False)==api.prompt(novelty,history,True)
    correct=api.score('CCCCCCO',history,task);repeat=api.score('CCCCCCO',history,novelty)
    assert correct['constraints_satisfied'] and correct['reward']==correct['task_reward']==1
    assert not correct['is_new_molecule'] and repeat['reward']==0
    for raw in ['CH3OH','CCO']:
        assert api.score(raw,history,task)['reward']==api.score(raw,history,novelty)['reward']==0
    task_rows=[];novel_rows=[];history=[]
    for _ in range(20):
        task_rows.append(api.score('CCCCCCO',history,task));novel_rows.append(api.score('CCCCCCO',history,novelty));history.append('CCCCCCO')
    assert sum(r['reward'] for r in task_rows)==20 and sum(r['reward'] for r in novel_rows)==1
    assert api.episode_summary(task_rows,[])['new_qualifying_molecules']==api.episode_summary(novel_rows,[])['new_qualifying_molecules']==1
