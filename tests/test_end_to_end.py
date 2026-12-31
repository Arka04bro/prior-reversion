"""Synthetic software test. All artifacts are isolated under pytest's temporary directory."""
import pytest
from pathlib import Path
from src.pipeline import Run
from src.utils.checkpointing import read, write
from src.visualization.figures import render
from src.report import report


class ToyEngine:
    tok=None
    calls=0
    def __init__(self):
        self.tok=self

    def chat(self,text):
        return [100]

    def encode(self,text,**kwargs):
        return [5]

    def generate(self,tasks):
        for _ in tasks:
            self.calls+=1
        return [dict(t,answer='35',final_text=r'\boxed{35}',prompt_ids=[100],
                     tokens=[9]*600,think_start=0,think_end=590,thinking_state='closed',
                     truncated=False,reasoning_length=590,status='valid') for t in tasks]


def test_pipeline_and_render(tmp_path):
    pytest.importorskip('torch')
    root=tmp_path/'synthetic_fixture'
    with pytest.raises(ValueError):
        Run('configs/full.yaml',root)
    r=Run(root=root)
    r.manifest.update(run_type='synthetic software test',benchmark={})
    r.engine=ToyEngine()
    with pytest.raises(ValueError):
        r.natural()
    for step in range(2,8):
        r.stage(step)
    out=read(root/'statistics.json')
    assert out['n']==10 and out['valid_probes']==20 and out['eligible']==1
    assert out['validation']['draws']==4
    assert out['rates']['CMR']['rate'] is None
    assert out['h3']['status']=='insufficient evidence'
    before=r.engine.calls
    for step in range(2,5):
        r.stage(step)
    assert r.engine.calls==before
    assert 'Inconclusive' in report(r.cfg,r.validation,out,dict(model='TEST',revision='TEST',dtype='TEST'))
    assert 'No matched-control contrasts are available.' in report(r.cfg,r.validation,out,dict(model='TEST',revision='TEST',dtype='TEST'))
    render(root,out,r.cfg,fixture=True)
    assert len(list((root/'figures').glob('*')))==30
    assert 'SYNTHETIC SOFTWARE TEST' in (root/'figures'/'01_budget.svg').read_text(encoding='utf8')


def test_no_gpu_fallback(tmp_path):
    from src.inference.model_loader import resolve
    with pytest.raises(RuntimeError,match='CUDA'):
        resolve({},dict(cuda=False),tmp_path)


def test_thinking_and_hf_decode_contract(monkeypatch):
    """Exercise the actual HF generation call on a randomly initialized tiny TEST network.

    The adaptation to CPU exists solely in this test. No checkpoint or output is retained.
    """
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import Qwen2Config,Qwen2ForCausalLM
    from src.inference.generation import Engine
    from src.utils.config import load
    torch.set_num_threads(1)
    cfg=load('configs/smoke.yaml')
    net=Qwen2ForCausalLM(Qwen2Config(vocab_size=128,hidden_size=16,intermediate_size=24,
                          num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
                          max_position_embeddings=128,bos_token_id=1,eos_token_id=2)).eval()
    original=torch.tensor
    def tensor(*args,**kwargs):
        if kwargs.get('device')=='cuda':
            kwargs['device']='cpu'
        return original(*args,**kwargs)
    monkeypatch.setattr(torch,'tensor',tensor)
    for name in ('synchronize','reset_peak_memory_stats','max_memory_allocated'):
        monkeypatch.setattr(torch.cuda,name,lambda:0)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(100,100))
    class Codec:
        pad_token_id=0
        chat_template='SYNTHETIC'
        def decode(self,ids,**kwargs):
            return 'TEST'
        def encode(self,text,**kwargs):
            return [9]
    e=Engine(net,Codec(),{'family':'r1'},cfg,[2],128)
    t=dict(kind='forced',budget=3,ids=[1,4,15],seed=7)
    out=e.generate([t,dict(t,ids=[1,15])])
    assert len(out)==2 and out[0]['prompt_ids']==t['ids']
    assert e.generate([dict(t,kind='natural')])[0]['answer'] is None
