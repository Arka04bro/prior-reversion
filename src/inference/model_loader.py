from ..utils.config import MODELS
from ..utils.checkpointing import read, write


def resolve(cfg, hw, root):
    if not hw['cuda']:
        raise RuntimeError('CUDA is required. CPU inference is disabled.')
    from huggingface_hub import model_info
    path=root/'model.json'
    dtype=cfg['precision']
    if dtype=='auto':
        dtype='bf16' if hw['bf16'] and hw['capability'][0]>=8 else 'fp16'
    if dtype=='bf16' and (not hw['bf16'] or hw['capability'][0]<8):
        raise RuntimeError('Requested native BF16 is unavailable')
    if path.exists():
        info=read(path)
        if info['dtype']!=dtype or info['model']!=cfg['model']:
            raise ValueError('Different precision or model on resume')
        return info
    def sha(rev):
        return model_info(cfg['model'],revision=rev).sha
    rev=sha(cfg['revision'])
    tok=rev if cfg['revision']==cfg['tokenizer_revision'] else sha(cfg['tokenizer_revision'])
    info=dict(model=cfg['model'],revision=rev,tokenizer_revision=tok,dtype=dtype,
              family=MODELS[cfg['model']],backend=cfg['backend'],quantization=cfg['quantization'])
    print('Resolved inference configuration',info)
    write(path,info)
    return info


def load_model(cfg,info):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    from transformers import GenerationConfig
    from .generation import Engine
    model=info['model']
    tok=AutoTokenizer.from_pretrained(model,revision=info['tokenizer_revision'])
    if not tok.chat_template:
        raise RuntimeError('No official template')
    model_cfg=AutoConfig.from_pretrained(model,revision=info['revision'])
    gen=GenerationConfig.from_pretrained(model,revision=info['revision'])
    dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[info['dtype']]
    quant=None
    if cfg['quantization']=='nf4':
        if cfg['backend']!='transformers':
            raise ValueError('NF4 option requires Transformers')
        from transformers import BitsAndBytesConfig
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                                 bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=False)
    if cfg['backend']=='transformers':
        net=AutoModelForCausalLM.from_pretrained(model,revision=info['revision'],
              dtype=dtype,device_map={'':0},quantization_config=quant).eval()
        if quant is None and net.dtype!=dtype:
            raise RuntimeError('Unexpected precision')
    else:
        from vllm import LLM
        net=LLM(model=model,revision=info['revision'],tokenizer_revision=info['tokenizer_revision'],
                dtype='half' if dtype==torch.float16 else 'bfloat16',
                generation_config='vllm',max_model_len=model_cfg.max_position_embeddings,
                seed=cfg['seed'],gpu_memory_utilization=0.85)
    eos=gen.eos_token_id or tok.eos_token_id
    return Engine(net,tok,info,cfg,eos if isinstance(eos,list) else [eos],model_cfg.max_position_embeddings)
