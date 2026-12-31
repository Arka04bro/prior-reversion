"""Single-stream sampled trajectories. Optional batched greedy probes."""
import gc
import time
from .prefix_probing import locate
from ..evaluation.answer_extraction import extract
from ..utils.logging import utc


def prompt_for(item):
    return item['problem_text']+r' Please reason step by step, and put your final answer within \boxed{}.'


def adaptive(tasks, size, execute, log, oom):
    queue=iter(tasks)
    from itertools import islice
    while block:=list(islice(queue,size)):
        while True:
            try:
                result=execute(block)
                break
            except oom:
                new=len(block)//2
                log(dict(time=utc(),old_batch=len(block),new_batch=new or None,
                         action='retry' if new else 'halt_singleton'))
                if not new:
                    raise
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            from itertools import chain
            size=new
            queue=chain(block[size:],queue)
            block=block[:size]
        yield from zip(block,result,strict=True)


class Engine:
    def __init__(self,net,tok,info,cfg,eos,limit):
        self.net,self.tok,self.info,self.cfg,self.eos,self.limit=net,tok,info,cfg,eos,limit

    def chat(self,prompt):
        kw={'enable_thinking':True} if self.info['family']=='qwen3' else {}
        rendered=self.tok.apply_chat_template([{'role':'user','content':prompt}],
                        tokenize=False,add_generation_prompt=True,**kw)
        if self.info['family']=='r1' and not rendered.rstrip().endswith('<think>'):
            raise RuntimeError('R1 chat template did not start reasoning. Check the pinned revision.')
        return self.tok.encode(rendered,add_special_tokens=False)

    def generate(self,tasks):
        import torch
        from transformers import GenerationConfig
        start=utc()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        kind=tasks[0]['kind']
        sample=kind!='forced'
        budget=tasks[0]['budget']
        if any(t['kind']!=kind or t['budget']!=budget for t in tasks) or (sample and len(tasks)!=1):
            raise ValueError('Only homogeneous greedy tasks may be batched')
        ids=[t['ids'] for t in tasks]
        width=max(map(len,ids))
        if width+budget>self.limit:
            raise ValueError('Context limit exceeded. No automatic truncation.')
        k=self.cfg['top_k'][self.info['family']]
        params=dict(temperature=self.cfg['temperature'],top_p=self.cfg['top_p'],top_k=k) if sample else {}
        torch.manual_seed(tasks[0]['seed'])
        if self.cfg['backend']=='transformers':
            pad=self.tok.pad_token_id
            pad=self.eos[0] if pad is None else pad
            x=torch.tensor([[pad]*(width-len(r))+r for r in ids],device='cuda')
            mask=torch.tensor([[0]*(width-len(r))+[1]*len(r) for r in ids],device='cuda')
            g=GenerationConfig(do_sample=sample,max_new_tokens=budget,eos_token_id=self.eos,
                               pad_token_id=pad,use_cache=True,**params)
            with torch.inference_mode():
                out=self.net.generate(input_ids=x,attention_mask=mask,generation_config=g,
                                      use_model_defaults=False)
            sequences=out[:,width:].tolist()
        else:
            from vllm import SamplingParams
            sp=SamplingParams(max_tokens=budget,temperature=params.get('temperature',0),
                              top_p=params.get('top_p',1),top_k=(k or -1) if sample else -1,
                              seed=tasks[0]['seed'],stop_token_ids=self.eos,detokenize=False)
            out=self.net.generate([{'prompt_token_ids':s} for s in ids],sp,use_tqdm=False)
            sequences=[list(r.outputs[0].token_ids) for r in out]
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        mem=torch.cuda.max_memory_allocated()
        free,total=torch.cuda.mem_get_info()
        results=[]
        for task,raw in zip(tasks,sequences,strict=True):
            end=next((j for j,x in enumerate(raw) if x in self.eos),None)
            tokens=raw if end is None else raw[:end+1]
            capped=end is None and len(tokens)>=budget
            prompt=self.tok.decode(task['ids'],skip_special_tokens=False)
            text=self.tok.decode(tokens,skip_special_tokens=False)
            if kind in ('forced','sampled'):
                a=b=None
                state='forced'
                final=r'\boxed{'+self.tok.decode(tokens,skip_special_tokens=True)
            else:
                # For continuations locate the boundary in the original chat + full completion.
                prior=task.get('prefix_length',0)
                chat=self.tok.decode(task['ids'][:len(task['ids'])-prior],skip_special_tokens=False)
                history=(task['ids'][-prior:] if prior else [])+tokens
                a,b,state=locate(chat,history,self.tok)
                final=self.tok.decode(history[b+len(self.tok.encode('</think>',add_special_tokens=False)):],
                                      skip_special_tokens=True) if b is not None else ''
            answer,status=extract(final,capped)
            if end is None and not capped:
                answer,status=None,'unknown_stop'
            if state not in ('forced','closed') and not capped:
                answer,status=None,'invalid_thinking'
            record={key:v for key,v in task.items() if key!='ids'}
            record.update(prompt=prompt,prompt_ids=task['ids'],chat_template=self.tok.chat_template,
                          text=text,tokens=tokens,think_start=a,think_end=b,thinking_state=state,
                          reasoning_length=None if a is None else (b if b is not None else len(history))-a,
                          final_text=final,answer=answer,status=status,truncated=capped,
                          stop_reason='eos' if end is not None else 'length' if capped else 'unknown',
                          sampling=dict(do_sample=sample,max_new_tokens=budget,min_p=0,**params),
                          model=self.info,started_utc=start,batch_seconds=elapsed,batch_size=len(tasks),
                          peak_allocated_bytes=mem,device_used_bytes_at_end=total-free)
            results.append(record)
        return results
