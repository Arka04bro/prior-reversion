import csv
import io
import json
from fractions import Fraction
from pathlib import Path

from .counterfactuals import CATEGORIES, TEMPLATES, solve, text
from ..utils.checkpointing import write
from ..utils.seeds import seed


def generate(master=7041):
    rows = []
    for i,(t,level,phrases,frame,settings) in enumerate(TEMPLATES):
        flip = seed(master,t)%2
        for j,(n,k) in enumerate(settings):
            order = [flip ^ j, 1-(flip ^ j)]
            a,b = [phrases[z] for z in order]
            ans = [Fraction(solve(t,n,k,z)) for z in order]
            d = abs(ans[0]-ans[1])
            pair = f'P{2*i+j+1:02d}'
            for idx,side in enumerate('AB'):
                rows.append(dict(pair_id=pair, problem_id=pair+side, category=CATEGORIES[i//5],
                                 template_id=t, split='development' if i%5<3 else 'held-out',
                                 problem_text=text(frame,n,k,(a,b)[idx]), constraint_a=a,
                                 constraint_b=b, active_constraint=side, correct_answer=str(ans[idx]),
                                 counterfactual_answer=str(ans[1-idx]), neutral_problem_text=text(frame,n,k,phrases[2]),
                                 solver_parameters=dict(n=n,k=k), generation_seed=master,
                                 difficulty_metadata=dict(level='simple' if level==1 else 'multi-step',
                                                          answer_type='integer' if ans[idx].denominator==1 else 'fraction'),
                                 answer_distance=str(d), off_by_one=d==1))
    return rows


def subset(rows, size):
    # Fixed first development pair per category for smoke testing.
    return [r for r in rows if size==50 or int(r['pair_id'][1:])%10==1]


def export(rows, directory='data/generated'):
    from .validators import validate
    directory = Path(directory)
    report = validate(rows)
    write(directory/'problems.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    buf = io.StringIO(newline='')
    table = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    table.writeheader()
    for r in rows:
        table.writerow({k:json.dumps(v) if isinstance(v,(dict,bool)) else v for k,v in r.items()})
    write(directory/'problems.csv',buf.getvalue())
    lines = ['# Minimal pairs | Answer key','',
             'Each exact answer is the other member’s counterfactual. The two questions differ in one marked span.']
    for a,b in zip(rows[::2],rows[1::2]):
        lines.extend(['',f"## {a['pair_id']} · {a['category']} · {a['template_id']} · {a['split']}",''])
        for r in [a,b]:
            phrase = r['constraint_'+r['active_constraint'].lower()]
            q = r['problem_text'].replace(phrase,'**'+phrase+'**',1)
            lines += [f"{r['active_constraint']}. {q} → **{r['correct_answer']}**",'']
        lines += [f"Neutral prompt — {a['neutral_problem_text']}",'',
                  f"Absolute difference {a['answer_distance']} · {a['difficulty_metadata']['level']}"]
    write(directory/'preview.md','\n'.join(lines)+'\n')
    write(directory/'validation.json',report)
    return report
