"""Synthetic saved-record fixtures only."""
import importlib.util
from pathlib import Path
import zipfile
import pytest
from src.utils.checkpointing import Store

spec=importlib.util.spec_from_file_location('audit_failures',Path('experiments/audit_failures.py'))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_audit_does_not_reclassify_censored_records(tmp_path):
    s=Store(tmp_path/'run',dict(test=True))
    r=dict(text='42}',final_text='\\boxed{42}',status='truncated',truncated=True,
           stop_reason='length',tokens=[1,2],prompt='TEST')
    s.save('forced','p',r)
    before=(tmp_path/'run/forced/p.json').read_bytes()
    audit=module.save_audit(tmp_path/'run',tmp_path/'audit')
    assert audit['groups']['forced']['capped_but_parseable_if_censoring_ignored']==1
    assert audit['flagged_records'][0]['status']=='truncated'
    assert (tmp_path/'run/forced/p.json').read_bytes()==before
    zpath=tmp_path/'run.zip'
    with zipfile.ZipFile(zpath,'w') as z:
        z.write(tmp_path/'run/forced/p.json','forced/p.json')
    assert module.audit(zpath)['groups']==audit['groups']


def test_audit_rejects_no_records(tmp_path):
    with pytest.raises(ValueError,match='No generation records'):
        module.audit(tmp_path)
