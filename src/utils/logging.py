from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import platform
import subprocess
from pathlib import Path
from .checkpointing import digest, fingerprint


def utc():
    return datetime.now(timezone.utc).isoformat()


def code_hash():
    return fingerprint({str(p.as_posix()): digest(p.read_bytes()) for d in ['src', 'experiments']
                        for p in sorted(Path(d).rglob('*.py'))})


def hardware():
    hw = {'platform': platform.platform(), 'python': platform.python_version(), 'cuda': False}
    packages = {}
    for name in ('torch transformers tokenizers accelerate huggingface-hub numpy sympy '
                 'matplotlib scipy pyyaml tqdm pytest nbformat bitsandbytes vllm').split():
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    hw['packages'] = packages
    if 'torch' in packages:
        import torch
        hw.update(torch_build=str(torch.__version__), cuda=torch.cuda.is_available(),
                  cuda_version=torch.version.cuda)
        if hw['cuda']:
            hw.update(gpu=torch.cuda.get_device_name(), bf16=torch.cuda.is_bf16_supported(),
                      memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                      capability=list(torch.cuda.get_device_capability()))
    try:
        hw['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                    stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        hw['git_commit'] = None
    return hw
