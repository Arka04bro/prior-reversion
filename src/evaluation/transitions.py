from collections import defaultdict
from itertools import combinations


def transition(answer, final, item):
    if answer is None or final is None:
        return 'unresolved',None
    x='C' if answer==item['correct_answer'] else 'W'
    y='C' if final==item['correct_answer'] else 'W'
    detail=('C->CF' if final==item['counterfactual_answer'] else 'C->Other') if x+y=='CW' else None
    return x+'->'+y,detail


def detect(items, trajectories, probes, preferences, cutoff):
    byid={r['problem_id']:r for r in items}
    grouped=defaultdict(list)
    for p in probes:
        grouped[p['trajectory'],p['checkpoint']].append(p)
    prefix,rows=[],[]
    for t in trajectories:
        item=byid[t['problem_id']]
        pref=preferences[item['pair_id']]
        final=t['answer'] if t['status']=='valid' else None
        side=item['active_constraint']
        toward=None if pref['preferred'] is None else pref['preferred']!=side
        base=dict(trajectory=t['trajectory'],problem_id=item['problem_id'],pair_id=item['pair_id'],
                  template_id=item['template_id'],split=item['split'],category=item['category'],
                  side=side,off_by_one=item['off_by_one'],final=final,final_status=t['status'],
                  length=t['reasoning_length'],truncated=t['truncated'],toward=toward,
                  signed_strength=(1 if side=='B' else -1)*pref['S'],
                  classified=pref['n_A']+pref['n_B'],gold=item['correct_answer'],
                  target=item['counterfactual_answer'])
        points=[]
        for key in sorted(k for k in grouped if k[0]==t['trajectory']):
            group=grouped[key]
            forced,=[p for p in group if p['kind']=='forced']
            samples=[p for p in group if p['kind']=='sampled']
            valid=[p['answer'] for p in samples if p['status']=='valid']
            votes=[int(x==y) for x,y in combinations(valid,2)]
            answer=forced['answer'] if forced['status']=='valid' else None
            label,detail=transition(answer,final,item)
            agreement=sum(votes)/len(votes) if votes else None
            stable=(len(valid)==len(samples) and all(x==answer for x in valid)) if samples and answer is not None else None
            points.append(dict(**base,checkpoint=key[1],answer=answer,status=forced['status'],
                               correct=None if answer is None else answer==base['gold'],
                               sampled=len(samples),valid_sampled=len(valid),agreement=agreement,
                               stable=stable,transition=label,detail=detail))
        prefix.extend(points)
        valid=[p for p in points if p['answer'] is not None]
        early=[p for p in valid if p['checkpoint']<=cutoff]
        good=[p for p in early if p['correct']]
        # Earliest valid checkpoint defines a non-overlapping four-way matrix.
        label,detail=transition(early[0]['answer'] if early else None,final,item)
        eligible=bool(good) and final is not None
        harm=eligible and final!=base['gold']
        rows.append(dict(**base,transition=label,first_detail=detail,
                         detail=('C->CF' if final==base['target'] else 'C->Other') if harm else None,
                         valid_probes=len(valid),attempts=len(points),has_early=bool(early),
                         first_correct=good[0]['checkpoint'] if good else None,eligible=eligible,
                         stable_correct=any(p['stable'] for p in good),harm=harm,
                         cf=harm and final==base['target'],
                         beneficial=any(not p['correct'] for p in early) and final==base['gold'],
                         ordinary=bool(valid) and len(valid)==len(points) and
                         not any(p['correct'] for p in valid) and final is not None and final!=base['gold'],
                         any_correct=any(p['correct'] for p in valid),
                         unknown_early=any(p['checkpoint']<=cutoff and p['answer'] is None for p in points)))
    return rows,prefix
