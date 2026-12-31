from pathlib import Path
import yaml

MODELS = {
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B': 'r1',
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B': 'r1',
    **{f'Qwen/Qwen3-{scale}': 'qwen3' for scale in ('1.7B', '4B', '8B')},
}


def load(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf8'))
    if cfg['model'] not in MODELS or cfg['thinking'] is not True:
        raise ValueError('Unknown model or unsupported reasoning mode')
    for key, options in dict(precision=['auto', 'fp16', 'bf16'], backend=['transformers', 'vllm'],
                             quantization=['none', 'nf4'], cluster=['pair_id', 'template_id']).items():
        if cfg[key] not in options:
            raise ValueError(key)
    if cfg['pairs'] not in (5, 50) or not 0 < cfg['top_p'] <= 1 or cfg['temperature'] <= 0:
        raise ValueError('Unsupported dataset size or sampling')
    if sorted(set(cfg['checkpoints'])) != cfg['checkpoints'] or min(cfg['checkpoints']) < 1:
        raise ValueError('Checkpoints must be increasing positive integers')
    for k in ('neutral_samples', 'rollouts', 'max_tokens', 'neutral_tokens', 'probe_tokens',
              'batch_size', 'bootstrap', 'permutations', 'continuations'):
        if not isinstance(cfg[k], int) or cfg[k] <= 0:
            raise ValueError(k)
    if cfg['sampled_probes'] < 0 or cfg['validation_prefixes'] < 0 or cfg['paraphrases'] not in (1, 2, 4):
        raise ValueError('Invalid branch settings')
    if type(cfg.get('preflight_tokens',1024)) is not int or cfg.get('preflight_tokens',1024)<=0:
        raise ValueError('Invalid preflight token budget')
    if type(cfg.get('preflight_require_closed',False)) is not bool:
        raise ValueError('Invalid preflight closure requirement')
    return cfg
