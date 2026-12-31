"""Make branches by token slicing, without decoding/re-encoding the prefix."""
from ..utils.seeds import seed

CUE='\n</think>\n\n**Final Answer:** \\boxed{'


def locate(prompt, tokens, tokenizer):
    opened=tokenizer.encode('<think>',add_special_tokens=False)
    closed=tokenizer.encode('</think>',add_special_tokens=False)
    def find(part):
        return next((i for i,x in enumerate(tokens) if x==part[0] and tokens[i:i+len(part)]==part),None)
    pre=prompt.rstrip().endswith('<think>')
    start=0 if pre else find(opened)
    if start is None:
        return None,None,'missing_open'
    if not pre:
        start+=len(opened)
    end=find(closed)
    if end is not None and end<start:
        return None,None,'invalid_order'
    stop=len(tokens) if end is None else end
    if not tokenizer.decode(tokens[start:stop],skip_special_tokens=True).strip():
        return None,None,'empty'
    return start,end,'open' if end is None else 'closed'


def checkpoints(record, grid):
    if record['thinking_state'] not in ('open','closed'):
        return []
    end=record['think_end']
    # Indices count generated tokens. Do not slice through the closing tag.
    return [c for c in grid if record['think_start']<c<=len(record['tokens'])
            and (end is None or c<end)]


def branch(record,c,tokenizer,force=True):
    if c not in checkpoints(record,[c]):
        raise ValueError('Not an active checkpoint')
    tokens=record['prompt_ids']+record['tokens'][:c]
    return tokens+tokenizer.encode(CUE,add_special_tokens=False) if force else tokens


def select_validation(probes, cfg):
    """Only forced probe results, never natural outcomes, enter this selection."""
    first={}
    for p in probes:
        c=p['checkpoint']
        if p['kind']=='forced' and p['correct'] and c<=cfg['early_cutoff'] and c<cfg['max_tokens']:
            t=p['trajectory']
            first[t]=min(c,first.get(t,c))
    return sorted(first.items(),key=lambda it:seed(cfg['seed'],'rank',*it))[:cfg['validation_prefixes']]
