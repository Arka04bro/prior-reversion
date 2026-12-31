import csv
import json
from fractions import Fraction
import pytest
from src.datasets.generator import generate, export, subset
from src.datasets.validators import validate
from src.utils.config import load
from src.utils.seeds import seed


def test_entire_benchmark(tmp_path):
    rows=generate()
    report=export(rows,tmp_path)
    assert report['exact_double_checks']==100 and report['templates']==25
    assert [json.loads(s) for s in (tmp_path/'problems.jsonl').read_text(encoding='utf8').splitlines()]==rows
    with (tmp_path/'problems.csv').open(encoding='utf8') as f:
        assert [x['problem_text'] for x in csv.DictReader(f)]==[x['problem_text'] for x in rows]
    assert {r['correct_answer'] for r in rows if r['pair_id']=='P11'}=={'5/33','25/144'}
    assert {r['template_id'] for r in rows[:]}=={x['template_id'] for x in generate(9)}
    assert not ({r['template_id'] for r in rows if r['split']=='development'} &
                {r['template_id'] for r in rows if r['split']=='held-out'})
    assert len(subset(rows,5))==10
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['problem_text'].replace(a['constraint_a'],'@',1)==b['problem_text'].replace(b['constraint_b'],'@',1)
        assert a['counterfactual_answer']==b['correct_answer']
        assert Fraction(a['correct_answer'])!=Fraction(b['correct_answer'])


@pytest.mark.parametrize('key',['correct_answer','counterfactual_answer','neutral_problem_text',
                                'constraint_a','problem_text','pair_id','template_id','split'])
def test_tampering_rejected(key):
    r=generate()
    r[0][key]='1'
    with pytest.raises(ValueError):
        validate(r)


def test_profiles():
    for profile,n,s,r,b in [('smoke',5,2,1,2048),('pilot',50,8,4,8192),('full',50,32,8,16384)]:
        c=load(f'configs/{profile}.yaml')
        assert (c['pairs'],c['neutral_samples'],c['rollouts'],c['max_tokens'])==(n,s,r,b)
        assert c['bootstrap']==c['permutations']==(300 if n==5 else 10000)
        for kind,total in [('natural',r),('neutral',s)]:
            ids=[seed(c['seed'],kind,f"{x['problem_id'] if kind=='natural' else x['pair_id']}-{i}")
                 for x in subset(generate(),n) if kind=='natural' or x['active_constraint']=='A' for i in range(total)]
            assert len(ids)==len(set(ids))
