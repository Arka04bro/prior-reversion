"""Synthetic test-only branch records for censoring and outcome independence."""
from src.evaluation.transitions import detect
from src.datasets.generator import generate
from src.inference.behavioral_prior import estimate
from src.statistics.analysis import analyze
from src.utils.config import load


def test_wrong_then_correct_then_loss_and_censoring():
    item=generate()[0]
    cfg=load('configs/smoke.yaml')
    prefs={item['pair_id']:estimate([])}
    raw=[dict(trajectory=str(i),problem_id=item['problem_id'],answer=x,truncated=x is None,
              reasoning_length=600,status='valid' if x else 'truncated')
         for i,x in enumerate(['35',None,'210'])]
    probes=[dict(kind='forced',trajectory=str(i),checkpoint=c,status='valid',answer=y)
            for i in range(2) for c,y in [(256,'1'),(512,'210')]]
    rows,points=detect([item],raw,probes,prefs,2048)
    assert rows[0]['transition']=='W->W' and rows[0]['harm'] and rows[0]['cf']
    assert not rows[1]['eligible'] and rows[2]['transition']=='unresolved'
    stats=analyze(rows,points,prefs,{},[],cfg)
    assert stats['rates']['conditional_harm']['n']==1
    assert stats['rates']['observed_harm_all_attempts']['n']==3
    assert stats['rates']['earliest_grid_harm']['n']==0
    assert stats['harm_missing_bounds']==[1/3,2/3]
    assert stats['h2']['n']==0


def test_empty_correct_prefix_cohort():
    item=generate()[0]
    prefs={item['pair_id']:estimate([])}
    raw=[dict(trajectory='a',problem_id=item['problem_id'],answer='1',truncated=False,
              reasoning_length=170,status='valid')]
    rows,points=detect([item],raw,[],prefs,2048)
    stats=analyze(rows,points,prefs,{},[],load('configs/smoke.yaml'))
    assert not rows[0]['ordinary'] and stats['rates']['CMR']['rate'] is None
    assert stats['valid_probes']==0
