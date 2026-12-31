"""Verify that preflight checks active reasoning without requiring early completion."""
from types import SimpleNamespace
import pytest
from src.pipeline import Run


@pytest.mark.parametrize('state,allowed',[('open',True),('closed',True),('empty',False),('missing_open',False)])
def test_mode_check(state,allowed):
    records={('check','mode'):dict(thinking_state=state,truncated=state=='open',tokens=[7]*128),
             ('speed','short'):dict(tokens=[7]*128,batch_seconds=2,peak_allocated_bytes=100)}
    run=object.__new__(Run)
    run.cfg=dict(pairs=5,rollouts=1,neutral_samples=2,neutral_tokens=2048,max_tokens=2048,
                 checkpoints=[256,512],probe_tokens=48,sampled_probes=0,
                 validation_prefixes=1,continuations=4,batch_size=1)
    run.items=[{}]*10
    run.hw=dict(memory_bytes=1000)
    run.manifest={}
    run.store=SimpleNamespace(get=lambda a,b:records[(a,b)])
    run.load_model=lambda:SimpleNamespace(chat=lambda p:[1],net=SimpleNamespace())
    run.task=lambda *args:args
    run.execute=lambda *args:None
    run.save=lambda:None
    if allowed:
        assert run.preflight()['observed_tokens_per_second']==64
        assert run.manifest['thinking_preflight']['state']==state
    else:
        with pytest.raises(RuntimeError):
            run.preflight()


def test_strict_preflight_keeps_diagnostic_before_halting():
    run=object.__new__(Run)
    run.cfg=dict(preflight_tokens=4096,preflight_require_closed=True)
    run.manifest={}
    test=dict(thinking_state='open',truncated=True,tokens=[7]*4096)
    run.store=SimpleNamespace(get=lambda *args:test)
    run.load_model=lambda:SimpleNamespace(chat=lambda p:[1])
    run.task=lambda *args:args
    run.execute=lambda *args:None
    run.save=lambda:None
    with pytest.raises(RuntimeError,match='Strict preflight'):
        run.preflight()
    assert run.manifest['thinking_preflight']['truncated']
