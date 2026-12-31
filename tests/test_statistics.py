"""Only synthetic statistics fixtures."""
import numpy as np
from src.datasets.generator import generate
from src.evaluation.controls import bank
from src.statistics.bootstrap import bootstrap,icc
from src.statistics.regression import logistic
from src.statistics.permutation import contrast
from src.statistics.power_analysis import simulate
from src.utils.config import load


def test_controls():
    items=generate()
    rows=[dict(problem_id=r['problem_id'],category=r['category'],split=r['split'],
               pair_id=r['pair_id'],ordinary=True,final='999') for r in items]
    targets=bank(items,rows,4)
    donors=[v['donor'] for v in targets.values() if v['donor']]
    assert len(set(donors))==len(donors)>50
    assert any(x['frequency'] for x in targets.values())
    for r in items:
        x=targets[r['problem_id']]
        if x['donor']:
            assert not x['donor'].startswith(r['pair_id'])
        for name in ('numerical','frequency','shuffled'):
            assert x[name] not in (r['correct_answer'],r['counterfactual_answer'])
        assert x['ordinary']==0
    assert bank(items[:2],[],4)['P01A']['shuffled'] is None


def test_resampling_and_sparsity():
    cfg=load('configs/smoke.yaml')
    rows=[dict(pair_id=i,template_id=i//2,harm=i%2,actual=1,control=0) for i in range(20) for _ in range(3)]
    for key in ['pair_id','template_id']:
        def repeat():
            return bootstrap(rows,key,lambda r:r['harm'],300,7)
        assert repeat()==repeat()
    assert icc(rows)==1
    assert contrast(rows,cfg)==contrast(rows,cfg)
    assert contrast(rows[:2],cfg)['permutation_p'] is None
    assert logistic([],'pair_id')['status']=='insufficient evidence'
    assert 0<=simulate(50,4,.02,.08,.1,reps=100)<=1


def test_regression():
    rng=np.random.default_rng(11)
    rows=[dict(pair_id=i%50,classified=4,length=int(rng.integers(256,2049)),
               signed_strength=rng.normal(),cf=int(rng.random()<.3)) for i in range(500)]
    assert logistic(rows,'pair_id')['status']=='exploratory'
