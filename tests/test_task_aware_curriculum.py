from dataclasses import asdict
from pathlib import Path
import pytest
from molrl.task_aware_curriculum import TaskAwareAPI,schedule
from molrl.tasks import load_tasks


def api():
    root=Path(__file__).resolve().parents[1]
    _,dev=load_tasks(root/'configs/tasks_train.yaml');_,heldout=load_tasks(root/'configs/tasks_eval.yaml')
    return TaskAwareAPI(dict(tasks=[asdict(t) for t in dev+heldout],prompt_variant='smiles_grounded'))


def test_same_original_task_prompt_throughout_curriculum_and_evaluation():
    a=api();history=['CH3OH','CCCCCCO']
    texts=[a.prompt(prefix+'dev_mw_logp',history,evaluation) for prefix in ['valid_','soft_','qual_','task_'] for evaluation in [False,True]]
    assert len(set(texts))==1
    assert '[100, 300]' in texts[0] and 'CH3OH' in texts[0]


def test_reward_ramp_and_original_task_metrics_are_separate():
    a=api()
    valid=a.score('CCO',[],'valid_dev_mw_logp')
    soft=a.score('CCO',[],'soft_dev_mw_logp')
    hard=a.score('CCO',[],'qual_dev_mw_logp')
    assert valid['reward']==1 and 0<soft['reward']<1 and hard['reward']==0
    assert all(not r['constraints_satisfied'] and r['task_reward']==0 for r in [valid,soft,hard])
    for prefix in ['valid_','soft_','qual_']:
        assert a.score('OCC',['CCO'],prefix+'dev_mw_logp')['reward']==0
        assert a.score('CH3OH',[],prefix+'dev_mw_logp')['reward']==0
        assert a.score('CCCCCCO',[],prefix+'dev_mw_logp')['reward']==1
        with pytest.raises(ValueError):a.validate_training_stage(prefix+'eval_mw_tpsa')
    assert a.prompt('qual_eval_mw_tpsa',[],True)


def test_fixed_task_schedule_and_equal_attempt_budgets():
    ids=['dev_mw_logp','dev_tpsa_hbd','dev_hba_rotatable']
    staged=schedule(ids,True);direct=schedule(ids,False)
    assert len(staged)==len(direct)==18
    assert all(s.startswith('valid_') for s in staged[:3])
    assert all(s.startswith('soft_') for s in staged[3:6])
    assert all(s.startswith('qual_') for s in staged[6:])
    assert all(s.startswith('qual_') for s in direct)
    assert all(sum(s.endswith(t) for s in staged)==6 for t in ids)


def test_soft_training_credit_does_not_inflate_qualifying_coverage():
    a=api();history=[];rows=[]
    for _ in range(20):
        rows.append(a.score('CCO',history,'soft_dev_mw_logp'));history.append('CCO')
    summary=a.episode_summary(rows,[])
    assert sum(r['reward'] for r in rows)>0
    assert summary['validity_rate']==1 and summary['unique_valid_molecules']==1
    assert summary['new_qualifying_molecules']==0 and summary['satisfaction_all_attempts']==0
    assert summary['mean_task_reward']==0
