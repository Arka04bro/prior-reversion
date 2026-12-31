"""Synthetic software tests only. No model weights or GPU needed."""
import copy
import pytest
from src.inference.prefix_probing import checkpoints, branch, locate, select_validation, CUE
from src.inference.generation import adaptive
from src.utils.checkpointing import Store
from src.utils.seeds import seed
from src.evaluation.transitions import transition,detect
from src.datasets.generator import generate


class Codec:
    def encode(self,s,**kwargs):
        return list(map(ord,s))

    def decode(self,tokens,**kwargs):
        return ''.join(map(chr,tokens))


def test_branch_invariance():
    tok=Codec()
    ids=tok.encode('x'*513+'</think>42')
    start,end,state=locate('<think>\n',ids,tok)
    assert (start,end,state)==(0,513,'closed')
    record=dict(tokens=ids,prompt_ids=[3],think_start=start,think_end=end,thinking_state=state)
    before=copy.deepcopy(record)
    assert checkpoints(record,[256,512,513,514,2048])==[256,512]
    assert branch(record,512,tok)==[3]+ids[:512]+tok.encode(CUE)
    assert branch(record,512,tok,False)==[3]+ids[:512] and record==before
    with pytest.raises(ValueError):
        branch(record,514,tok)
    assert locate('',tok.encode('<think>\n</think>'),tok)[2]=='empty'
    assert locate('',tok.encode('42'),tok)[2]=='missing_open'
    assert locate('',tok.encode('<think>abc'),tok)[2]=='open'


def test_blind_selection():
    probes=[dict(trajectory=str(i),kind='forced',correct=True,checkpoint=c,final=i) for i in range(10) for c in [512,256]]
    cfg=dict(early_cutoff=512,max_tokens=1024,seed=0,validation_prefixes=3)
    a=select_validation(probes,cfg)
    b=select_validation([dict(p,final='wrong') for p in reversed(probes)],cfg)
    assert a==b and all(c==256 for t,c in a)
    assert seed(1,'neutral','X')!=seed(1,'natural','X')


def test_transition_counts():
    a=generate()[0]
    for x,y,label in [('210','210','C->C'),('210','35','C->W'),('35','210','W->C'),
                      ('1','35','W->W'),(None,'35','unresolved')]:
        assert transition(x,y,a)[0]==label
    assert transition('210','0',a)[1]=='C->Other'
    traces=[dict(problem_id=a['problem_id'],trajectory=str(i),answer=x,status='valid' if x else 'truncated',
                 truncated=not x,reasoning_length=2000) for i,x in enumerate(['35','210',None,'1'])]
    probes=[dict(trajectory=str(i),kind='forced',status='valid',answer='210' if i in [0,2] else '1',checkpoint=c)
            for i in range(4) for c in (256,512)]
    probes+=[dict(trajectory='0',kind='sampled',status='valid',answer=s,checkpoint=256) for s in ('1','210')]
    prefs={'P01':dict(preferred='B',S=-1,n_A=1,n_B=3)}
    rows,pts=detect([a],traces,probes,prefs,2048)
    assert len(pts)==8 and len(rows)==4 and sum(r['harm'] for r in rows)==1
    assert pts[0]['agreement']==0 and not pts[0]['stable']
    assert rows[0]['cf'] and rows[0]['toward'] and rows[1]['beneficial']
    assert not rows[2]['eligible'] and rows[3]['ordinary']


def test_resume(tmp_path):
    s=Store(tmp_path,{'id':0})
    s.save('natural','one',dict(seed=3))
    (tmp_path/'broken.tmp').write_text('{')
    s2=Store(tmp_path,{'id':0})
    assert s2.get('natural','one')['seed']==3 and s2.get('natural','two') is None
    with pytest.raises(ValueError):
        Store(tmp_path,{'id':1})
    with pytest.raises(ValueError):
        s.save('natural','one',dict(seed=4))
    (tmp_path/'natural'/'one.json').write_text('{"key":"wrong"}')
    with pytest.raises(ValueError):
        s2.get('natural','one')


def test_oom_keeps_every_task():
    logs=[]
    def forward(rows):
        if len(rows)>2:
            raise MemoryError
        return rows
    assert list(adaptive(range(7),4,forward,logs.append,MemoryError))==[(i,i) for i in range(7)]
    assert logs[0]['new_batch']==2
    with pytest.raises(MemoryError):
        list(adaptive([1],1,lambda _:(_ for _ in ()).throw(MemoryError),logs.append,MemoryError))
