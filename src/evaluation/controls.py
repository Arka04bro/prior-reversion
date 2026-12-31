"""Controls defined without consulting the focal trajectory's wrong answer."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import log1p
import random
from scipy.optimize import linear_sum_assignment
from ..utils.seeds import seed


def shuffle(items, master):
    """Random minimum-cost assignment without donor reuse. Dummy columns mark unmatched rows."""
    by_stratum=defaultdict(list)
    assigned={}
    for x in items:
        by_stratum[x['category'],x['split'],x['difficulty_metadata']['answer_type']].append(x)
    for key,group in by_stratum.items():
        group.sort(key=lambda x:x['problem_id'])
        rng=random.Random(seed(master,'shuffle',*key))
        def cost(x,y):
            if (x['pair_id']==y['pair_id'] or
                    y['counterfactual_answer'] in (x['correct_answer'],x['counterfactual_answer'])):
                return 100000
            mismatch=x['difficulty_metadata']['level']!=y['difficulty_metadata']['level']
            g,h,z=map(F,(x['correct_answer'],x['counterfactual_answer'],y['counterfactual_answer']))
            gap=abs(log1p(float(abs(z-g)))-log1p(float(abs(h-g))))
            magnitude=abs(log1p(float(abs(h)))-log1p(float(abs(z))))
            return 20*mismatch+gap+magnitude+rng.random()
        matrix=[[cost(x,y) for y in group]+[10000]*len(group) for x in group]
        for i,j in zip(*linear_sum_assignment(matrix)):
            if j<len(group):
                assigned[group[i]['problem_id']]=group[j]
    return assigned


def bank(items, rows, master):
    targets={}
    shuffled_map=shuffle(items,master)
    ordinary=defaultdict(list)
    for r in rows:
        if r['ordinary']:
            ordinary[r['problem_id']].append(r)
    for x in items:
        g,h=F(x['correct_answer']),F(x['counterfactual_answer'])
        # One random permutation per stratum with excluded self and value collisions.
        candidates=[y for y in items if y['category']==x['category'] and y['split']==x['split']
                    and y['pair_id']!=x['pair_id'] and F(y['counterfactual_answer']) not in (g,h)
                    and y['difficulty_metadata']['answer_type']==x['difficulty_metadata']['answer_type']]
        def loss(z):
            return abs(log1p(float(abs(z)))-log1p(float(abs(h)))) + abs(
                log1p(float(abs(z-g)))-log1p(float(abs(h-g))))
        shuffled=shuffled_map.get(x['problem_id'])
        # Reflection at the correct answer preserves absolute distance exactly.
        alt=2*g-h
        ok=alt>=0 and (alt.denominator==1 if g.denominator==1 else alt<=1 and alt.denominator>1)
        # Cross-fit the error histogram. Zero-frequency targets require an unseen alternative.
        hist=Counter(F(r['final']) for r in rows if r['ordinary'] and r['pair_id']!=x['pair_id']
                     and r['category']==x['category'] and r['split']==x['split'])
        pool={F(y['counterfactual_answer']) for y in candidates}|set(hist)
        pool={z for z in pool if z not in (g,h) and z>=0 and hist[z]==hist[h] and
              ((g.denominator==1 and z.denominator==1) or (g.denominator>1 and z.denominator>1 and z<=1))}
        freq=min(pool,key=lambda z:(loss(z),z)) if hist and pool else None
        matched=ordinary[x['problem_id']]
        targets[x['problem_id']]=dict(
            shuffled=shuffled['counterfactual_answer'] if shuffled else None,
            donor=shuffled['problem_id'] if shuffled else None,
            numerical=str(alt) if ok else None,frequency=str(freq) if freq is not None else None,
            histogram_n=sum(hist.values()),target_frequency=hist[h],ordinary_n=len(matched),
            ordinary_hits=sum(r['final']==x['counterfactual_answer'] for r in matched),
            ordinary=sum(r['final']==x['counterfactual_answer'] for r in matched)/len(matched) if matched else None)
    return targets
