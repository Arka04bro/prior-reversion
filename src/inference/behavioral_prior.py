import math
import re
from collections import Counter
from ..evaluation.answer_extraction import AMBIG, boxes, extract
from ..evaluation.symbolic_checker import normalize

LABELS=['constraint_A','constraint_B','explicitly_ambiguous','both_interpretations','other','extraction_failure']


def neutral_prompt(item, i, variants):
    text=item['neutral_problem_text']
    # Rewrite the mathematical request without introducing a choice list.
    replacements=[
        ('What is the probability', 'How many', 'how many'),
        ('Find the probability', 'Determine how many', 'determine how many'),
        ('Calculate the probability', 'Calculate how many', 'calculate how many'),
        ('Give the probability', 'Work out how many', 'work out how many')]
    v=i%variants
    for old,new in zip(replacements[0],replacements[v]):
        if old in text:
            text=text.replace(old,new,1)
            break
    if v:
        text=text.removesuffix('?')+'.'
    return text + (
        '\nExplain your interpretation briefly in your response. Put any exact numerical answer in \\boxed{}.')


def classify(item, text, truncated=False):
    """Only the neutral final response is visible here. Evidence conflicts abstain."""
    if item['active_constraint']!='A':
        raise ValueError('Use the A row as canonical key')
    if truncated:
        return 'extraction_failure',True
    a,b=item['correct_answer'],item['counterfactual_answer']
    values={normalize(s) for s in boxes(text)}
    evidence=[]
    for side in 'ab':
        pattern=r'(?<!\w)'+re.escape(item['constraint_'+side])+r'(?!\w)'
        evidence.append(bool(re.search(pattern,text,re.I)))
    if {a,b}<=values:
        return 'both_interpretations',False
    if all(evidence) and re.search(r'\b(?:both|two cases|two interpretations)\b',text,re.I):
        return 'both_interpretations',True
    if AMBIG.search(text):
        return 'explicitly_ambiguous',True
    if all(evidence):
        return 'other',True
    ans,status=extract(text)
    if ans in (a,b):
        side=int(ans==b)
        if evidence[1-side] or re.search(r'\b(?:not|neither|instead of|rather than)\b',text,re.I):
            return 'other',True
        return LABELS[side],not evidence[side]
    if status=='valid' or status=='ambiguous':
        return 'other',True
    return 'extraction_failure',True


def wilson(x,n):
    if not n:
        return None
    z=1.95996398454
    p=x/n
    center=p+z*z/(2*n)
    half=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [max(0,(center-half)/(1+z*z/n)), min(1,(center+half)/(1+z*z/n))]


def estimate(samples):
    counts=Counter(s['label'] for s in samples)
    a,b=counts[LABELS[0]],counts[LABELS[1]]
    n=len(samples)
    return dict(counts={k:counts[k] for k in LABELS},n=n,n_A=a,n_B=b,
                P_A=a/(a+b) if a+b else None,interval=wilson(a,a+b),
                S=math.log((a+0.5)/(b+0.5)),preferred='A' if a>b else 'B' if b>a else None,
                ambiguous=(counts[LABELS[2]]+counts[LABELS[3]])/n if n else None,
                unclassified=(counts['other']+counts['extraction_failure'])/n if n else None,
                review=sum(s['review'] for s in samples))
