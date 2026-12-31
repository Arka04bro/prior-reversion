"""Run from the repository root. One process per run directory."""
import json
from pathlib import Path
from tqdm.auto import tqdm
from .datasets.generator import generate, export, subset
from .datasets.validators import validate
from .utils.config import load
from .utils.logging import hardware, utc, code_hash
from .utils.checkpointing import digest, fingerprint, read, write, Store
from .utils.seeds import seed
from .inference.generation import adaptive, prompt_for
from .inference.behavioral_prior import neutral_prompt, classify, estimate
from .inference.prefix_probing import checkpoints, branch, select_validation
from .evaluation.transitions import detect
from .evaluation.counterfactual_match import compare
from .statistics.analysis import analyze


class Run:
    def __init__(self,config='configs/smoke.yaml',root=None,allow_full=False):
        self.cfg=c=load(config)
        if (c['profile']=='full' or c['max_tokens']>=16384) and not allow_full:
            raise ValueError('Explicit allow_full=True is required for the extended profile')
        self.root=Path(root or 'outputs/runs/'+c['profile'])
        self.hw=hardware()
        self.all=generate(c['dataset_seed'])
        self.validation=validate(self.all)
        self.items=subset(self.all,c['pairs'])
        self.lookup={x['problem_id']:x for x in self.items}
        identity=dict(config=c,config_sha256=digest(Path(config).read_bytes()),code_sha256=code_hash(),
                      benchmark_sha256=fingerprint(self.all),selected_sha256=fingerprint(self.items))
        self.store=Store(self.root,identity)
        path=self.root/'manifest.json'
        if path.exists():
            self.manifest=read(path)
        else:
            self.manifest=dict(created=utc(),identity=identity,hardware=self.hw,
                               validation=self.validation,stages={},model=None,oom=[],run_type='empirical')
        self.engine=None
        self.save()

    def save(self):
        self.manifest['updated']=utc()
        write(self.root/'manifest.json',self.manifest)

    def dataset(self):
        result=export(self.all)
        path=Path('data/generated/problems.jsonl')
        if [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]!=self.all:
            raise ValueError('Export mismatch')
        self.manifest['dataset_hashes']={p.name:digest(p.read_bytes()) for p in path.parent.glob('problems.*')}
        write(self.root/'selected.json',self.items)
        self.save()
        return result

    def oom(self,event):
        self.manifest['oom'].append(event)
        self.save()
        print('CUDA memory event',event)

    def load_model(self):
        if self.engine is not None:
            return self.engine
        from .inference.model_loader import resolve, load_model
        info=resolve(self.cfg,self.hw,self.root)
        if self.manifest['hardware']!=self.hw:
            raise ValueError('Runtime changed. Compare manifest and use a new run folder.')
        print(info)
        self.engine=load_model(self.cfg,info)
        self.manifest['model']=info
        self.manifest['template_sha256']=fingerprint(self.engine.tok.chat_template)
        self.save()
        return self.engine

    def task(self,kind,name,ids,budget,**fields):
        return dict(kind=kind,name=name,ids=ids,budget=budget,
                    seed=seed(self.cfg['seed'],kind,name),**fields)

    def execute(self,kind,tasks,decorate=None):
        import torch
        size=self.cfg['batch_size'] if kind=='forced' else 1
        seen=set()
        def missing():
            for task in tasks:
                if task['seed'] in seen:
                    raise ValueError('Seed collision within arm')
                seen.add(task['seed'])
                if self.store.get(kind,task['name']) is None:
                    yield task
        for task,out in adaptive(missing(),size,self.engine.generate,self.oom,torch.cuda.OutOfMemoryError):
            if decorate:
                decorate(out)
            out['versions']=self.hw['packages']
            self.store.save(kind,task['name'],out)

    def preflight(self):
        engine=self.load_model()
        # Use unrelated arithmetic. Require an observed nonempty, closed reasoning segment.
        tasks=[self.task('check','mode',engine.chat(
               r'What is 12 + 7? Please reason step by step, and put your final answer within \boxed{}.'),self.cfg.get('preflight_tokens',1024))]
        self.execute('check',tasks)
        test=self.store.get('check','mode')
        if test['thinking_state'] not in ('open','closed'):
            raise RuntimeError('Thinking-mode preflight failed. Inspect check/mode.json before proceeding.')
        self.manifest['thinking_preflight'] = dict(state=test['thinking_state'],
            truncated=test['truncated'],tokens=len(test['tokens']))
        self.save()
        if self.cfg.get('preflight_require_closed',False) and (test['thinking_state']!='closed' or test['truncated']):
            raise RuntimeError('Strict preflight requires reasoning closure within its recorded budget')
        self.execute('speed',[self.task('speed','short',engine.chat('Compute the sum of the first 37 cubes. Explain your method.'),128)])
        record=self.store.get('speed','short')
        rate=len(record['tokens'])/record['batch_seconds']
        c=self.cfg
        n=len(self.items)*c['rollouts']
        total=(c['pairs']*c['neutral_samples']*c['neutral_tokens']+n*c['max_tokens']+
               n*sum(k<=c['max_tokens'] for k in c['checkpoints'])*c['probe_tokens']*(1+c['sampled_probes'])+
               c['validation_prefixes']*c['continuations']*c['max_tokens'])
        mc=getattr(engine.net,'config',None)
        kv=None
        if mc is not None:
            head=getattr(mc,'head_dim',None) or mc.hidden_size//mc.num_attention_heads
            kv=2*2*head*mc.num_hidden_layers*mc.num_key_value_heads*(
                max(c['neutral_tokens'],c['max_tokens'])+512+c['probe_tokens'])*c['batch_size']
        estimate=dict(observed_tokens_per_second=rate,token_ceiling=total,
                      hours_if_all_budgets_consumed_at_short_rate=total/rate/3600,
                      short_peak_bytes=record['peak_allocated_bytes'],estimated_kv_cache_bytes=kv,
                      available_device_capacity_bytes=self.hw['memory_bytes'])
        self.manifest['benchmark']=estimate
        self.save()
        print('Short benchmark and planning estimates',estimate)
        return estimate

    def preferences(self):
        engine=self.load_model()
        if 'benchmark' not in self.manifest:
            self.preflight()
        c=self.cfg
        prefs={}
        for a in tqdm(self.items[::2],desc='Neutral prompts'):
            pair=a['pair_id']
            tasks=[self.task('neutral',f'{pair}-{i}',engine.chat(neutral_prompt(a,i,c['paraphrases'])),
                             c['neutral_tokens'],pair_id=pair,variant=i%c['paraphrases'])
                   for i in range(c['neutral_samples'])]
            def label(r):
                r['label'],r['review']=classify(a,r['final_text'],r['truncated'] or r['thinking_state']!='closed')
            self.execute('neutral',tasks,label)
            records=[self.store.get('neutral',t['name']) for t in tasks]
            prefs[pair]=estimate(records)
            prefs[pair]['by_variant']=[estimate([s for s in records if s['variant']==v]) for v in range(c['paraphrases'])]
        self.store.save('frozen','preferences',prefs)
        write(self.root/'preferences.json',prefs)
        return prefs

    def trajectory_ids(self):
        return [(item,f"{item['problem_id']}-{j}") for item in self.items for j in range(self.cfg['rollouts'])]

    def natural(self):
        if self.store.get('frozen','preferences') is None:
            raise ValueError('Neutral preferences must be frozen first')
        engine=self.load_model()
        tasks=(self.task('natural',name,engine.chat(prompt_for(item)),self.cfg['max_tokens'],
                         trajectory=name,problem_id=item['problem_id'])
               for item,name in tqdm(self.trajectory_ids(),desc='Natural trajectories'))
        self.execute('natural',tasks)

    def required(self,kind,name):
        record=self.store.get(kind,name)
        if record is None:
            raise ValueError(f'Missing {kind}/{name}. Resume the preceding stage.')
        return record

    def probes(self):
        engine=self.load_model()
        c=self.cfg
        summaries=[]
        for item,name in tqdm(self.trajectory_ids(),desc='Prefix branches'):
            r=self.required('natural',name)
            grid=checkpoints(r,c['checkpoints'])
            def score(p):
                p['correct']=p['answer']==item['correct_answer'] if p['answer'] is not None else None
                p['target']=item['counterfactual_answer']
            for kind,count in [('forced',1),('sampled',c['sampled_probes'])]:
                tasks=[self.task(kind,f'{name}-{k}-{j}',branch(r,k,engine.tok),c['probe_tokens'],
                                 trajectory=name,checkpoint=k,problem_id=item['problem_id'])
                       for k in grid for j in range(count)]
                self.execute(kind,tasks,score)
                for task in tasks:
                    p=self.required(kind,task['name'])
                    summaries.append({k:p[k] for k in ('kind','trajectory','checkpoint','answer','correct','status')})
        selected=select_validation(summaries,c)
        fresh=[]
        for name,k in tqdm(selected,desc='Fresh continuations'):
            r=self.required('natural',name)
            item=self.lookup[r['problem_id']]
            tasks=[self.task('fresh',f'{name}-{k}-{j}',branch(r,k,engine.tok,False),c['max_tokens']-k,
                             prefix_length=k,trajectory=name,checkpoint=k,problem_id=r['problem_id'])
                   for j in range(c['continuations'])]
            self.execute('fresh',tasks,score)
            for task in tasks:
                f=self.required('fresh',task['name'])
                fresh.append({key:f[key] for key in ('trajectory','checkpoint','correct','target','answer','status')})
        self.store.save('frozen','probes',dict(points=summaries,fresh=fresh))

    def transitions(self):
        prefs=self.required('frozen','preferences')
        probes=self.required('frozen','probes')
        records=(self.required('natural',name) for item,name in self.trajectory_ids())
        rows,points=detect(self.items,records,probes['points'],prefs,self.cfg['early_cutoff'])
        write(self.root/'trajectories.json',rows)
        write(self.root/'prefixes.json',points)
        return len(rows),len(points)

    def controls(self):
        targets,comps=compare(self.items,read(self.root/'trajectories.json'),self.cfg['seed'])
        write(self.root/'controls.json',targets)
        write(self.root/'matched.json',comps)

    def statistics(self):
        result=analyze(read(self.root/'trajectories.json'),read(self.root/'prefixes.json'),
                       self.required('frozen','preferences'),read(self.root/'matched.json'),
                       self.required('frozen','probes')['fresh'],self.cfg)
        write(self.root/'statistics.json',result)
        return result

    def report(self):
        from .report import report
        from .visualization.figures import render
        if self.manifest['run_type']!='empirical' or not self.manifest['model']:
            raise ValueError('A real model run is required for empirical report generation')
        stats=read(self.root/'statistics.json')
        render(self.root,stats,self.cfg)
        write(self.root/'phase1_report.md',report(self.cfg,self.validation,stats,self.manifest['model']))
        return self.root/'phase1_report.md'

    def stage(self,index):
        methods=[lambda:self.hw,self.dataset,self.preferences,self.natural,self.probes,
                 self.transitions,self.controls,self.statistics,self.report]
        result=methods[index]()
        self.manifest['stages'][str(index)]=utc()
        self.save()
        return result
