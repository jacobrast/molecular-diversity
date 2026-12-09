import pytest
from molrl.string_curriculum import score, prompt, episode_summary, advantages, BUDGET


def test_text_garbage_and_literal_identity():
    assert score('not a molecule!', [], 'text')['reward'] == 1
    assert score('  red\n', ['red'], 'text')['reward'] == 0
    assert score('Red', ['red'], 'text')['reward'] == 1
    assert score('1', [], 'text')['reward'] == 1
    assert score(' ', [], 'text')['reward'] == 0


def test_smiles_validity_but_no_canonicalization():
    assert score('CCO', [], 'smiles')['reward'] == 1
    assert score('OCC', ['CCO'], 'smiles')['reward'] == 1
    assert score(' CCO ', ['CCO'], 'smiles')['reward'] == 0
    assert score('C', [], 'smiles')['reward'] == 1
    assert score('C1CC', [], 'smiles')['reward'] == 0


@pytest.mark.parametrize('raw', ['CCO ethanol', '```\nCCO\n```', 'Here is CCO', '1. CCO', 'CCO\nCCN'])
def test_no_favorable_extraction(raw):
    assert not score(raw, [], 'smiles')['valid']


def test_complete_history_includes_invalid_and_duplicates():
    import json
    history = ['bad molecule!', 'CCO', 'CCO', 'x\ny']
    for stage in ['text', 'smiles']:
        text = prompt(stage, history)
        assert json.dumps(history) in text
        assert 'canonical' not in text.lower()


def test_twenty_attempts_and_prefill():
    initial=['0'];history=list(initial);rows=[]
    for i in range(20):
        raw=str(i)
        rows.append(score(raw, history, 'text'));history.append(raw)
    s=episode_summary(rows, initial)
    assert s['attempts']==20 and s['unique_valid_strings']==20
    assert s['new_valid_strings']==19 and not s['full_twenty']
    with pytest.raises(AssertionError):episode_summary(rows[:-1], initial)


def test_invalid_attempt_consumes_budget():
    history=[];rows=[]
    for raw in ['C1CC']+['C']*19:
        rows.append(score(raw, history, 'smiles'));history.append(raw)
    s=episode_summary(rows, [])
    assert s['attempts']==20 and s['validity_rate']==19/20
    assert s['new_valid_strings']==1


def test_returns_and_no_std_normalization():
    a=advantages([[1.]*20, [0.]*20])
    assert a[0][0]==1 and a[0][-1]==1/20
    assert a[1][0]==-1
    assert all(v==0 for row in advantages([[1.]*20]*4) for v in row)
    b=advantages([[.5]*20, [0.]*20])
    assert b[0][0]==.5
    with pytest.raises(ValueError):advantages([[1.]*20])
