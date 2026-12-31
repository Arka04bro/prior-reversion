"""Rebuild the CPU deliverables without creating any model observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.utils.logging import hardware, utc, code_hash
from src.utils.config import load
from src.utils.checkpointing import digest, write, read
from src.datasets.generator import generate, export
from src.report import report

if __name__=='__main__':
    configs=sorted(Path('configs').glob('*.yaml'))
    cfg=load('configs/smoke.yaml')
    result=export(generate(cfg['dataset_seed']))
    hw=hardware()
    manifest=dict(utc=utc(),run_type='CPU validation only',hardware=hw,code_sha256=code_hash(),
                  config_hashes={p.name:digest(p.read_bytes()) for p in configs},
                  dataset_hashes={p.name:digest(p.read_bytes()) for p in Path('data/generated').glob('*')},
                  model_inference='NOT RUN',model_revision=None,tokenizer_revision=None,
                  requested_model=cfg['model'],dataset_seed=cfg['dataset_seed'],seed=cfg['seed'],
                  validation=result)
    write('outputs/manifest.json',manifest)
    write('outputs/phase1_report.md',report(cfg,result))
    for path in ('data/external','data/processed','figures'):
        Path(path).mkdir(exist_ok=True,parents=True)
    print(manifest)
