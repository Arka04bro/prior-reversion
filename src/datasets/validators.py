from collections import Counter
from fractions import Fraction
from .counterfactuals import CATEGORIES, TEMPLATES, enumerate_solution, text, solve


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(rows):
    require(len(rows)==100 and len(set(r['problem_text'] for r in rows))==100,'size or duplicate')
    require(len(set(r['neutral_problem_text'] for r in rows))==50,'neutral uniqueness')
    require(len(set(r['generation_seed'] for r in rows))==1,'mixed seeds')
    counts = Counter(r['category'] for r in rows)
    require(counts=={c:20 for c in CATEGORIES},'imbalance')
    for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])):
        pair = f'P{i+1:02d}'
        t,level,choices,frame,settings = TEMPLATES[i//2]
        n,k = settings[i%2]
        require(frame.count('@')==1 and a['correct_answer'] != b['correct_answer'],pair)
        require(a['constraint_a'] in a['problem_text'] and b['constraint_b'] in b['problem_text'] and
                a['problem_text'].replace(a['constraint_a'],'@',1)==
                b['problem_text'].replace(b['constraint_b'],'@',1),f'{pair} changed span')
        for side,r,other in [('A',a,b),('B',b,a)]:
            require((r['pair_id'],r['problem_id'],r['active_constraint'])==(pair,pair+side,side),pair)
            require(r['category']==CATEGORIES[i//10] and r['template_id']==t and
                    r['solver_parameters']==dict(n=n,k=k) and
                    r['split']==('development' if (i//2)%5<3 else 'held-out'),pair)
            require({r['constraint_a'],r['constraint_b']}==set(choices[:2]) and
                    r['constraint_a']==other['constraint_a'],pair)
            word = r['constraint_'+side.lower()]
            idx = choices.index(word)
            require(r['problem_text']==text(frame,n,k,word) and
                    r['neutral_problem_text']==text(frame,n,k,choices[2]),pair)
            gold = Fraction(r['correct_answer'])
            require(gold==solve(t,n,k,idx)==enumerate_solution(t,n,k,idx),f'{pair} solver disagreement')
            require(r['counterfactual_answer']==other['correct_answer'],pair)
            dist = abs(gold-Fraction(r['counterfactual_answer']))
            require(dist>0 and str(dist)==r['answer_distance'] and (dist==1)==r['off_by_one'],pair)
            require(r['difficulty_metadata']==dict(level='simple' if level==1 else 'multi-step',
                    answer_type='integer' if gold.denominator==1 else 'fraction'),pair)
    return dict(pairs=50,problems=100,templates=25,exact_double_checks=100,
                off_by_one_pairs=sum(r['off_by_one'] for r in rows[::2]),
                problems_by_category=dict(counts),problems_by_split=dict(Counter(r['split'] for r in rows)),
                status='passed')
