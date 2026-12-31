from collections import Counter, defaultdict
import numpy as np
from .bootstrap import metric, icc, interval, INSUFFICIENT
from .permutation import contrast
from .regression import logistic,preference_sensitivity


def directional(eligible,prefs,cfg):
    groups=defaultdict(lambda: {True:[],False:[]})
    for r in eligible:
        if r['toward'] is not None:
            groups[r['pair_id']][r['toward']].append(r)
    obs=[]
    for pair,arms in groups.items():
        if not all(arms.values()):
            continue
        def rate(group):
            return sum(x['cf'] for x in group)/len(group)
        obs.append(dict(pair_id=pair,template_id=arms[True][0]['template_id'],
                        actual=rate(arms[True]),control=rate(arms[False])))
    out=contrast(obs,cfg)
    # Draw one preference per pair and replicate, shared across both sides and all rollouts.
    if obs:
        rng=np.random.default_rng(cfg['seed'])
        draws=[]
        for o in obs:
            pr=prefs[o['pair_id']]
            p=rng.beta(pr['n_A']+.5,pr['n_B']+.5,size=cfg['bootstrap'])
            sign=np.where((p>.5)==(pr['preferred']=='A'),1,-1)
            draws.append(sign*(o['actual']-o['control']))
        out['preference_only_interval']=interval(np.mean(draws,axis=0))
    return out


def analyze(rows,points,prefs,comparisons,fresh,cfg):
    def m(group,field):
        return metric(group,field,cfg)
    eligible=[r for r in rows if r['eligible']]
    harm=[r for r in eligible if r['harm']]
    complete=[r for r in rows if r['final'] is not None]
    wrong=[r for r in rows if r['ordinary']]
    active=[p for p in points if p['correct'] is not None]
    late=[dict(r,late=r['any_correct'] and r['final']!=r['gold']) for r in complete]
    changes={}
    for key,selected in [('no_off_by_one',[r for r in eligible if not r['off_by_one']]),
                         ('stable',[r for r in eligible if r['stable_correct']]),
                         ('held_out',[r for r in eligible if r['split']=='held-out']),
                         ('development',[r for r in eligible if r['split']=='development']),
                         ('early_512',[r for r in eligible if r['first_correct']<=512]),
                         ('well_classified',[r for r in eligible if r['classified']>=4]),
                         ('short',[r for r in eligible if r['length']<=2048]),
                         ('long',[r for r in eligible if r['length']>2048])]:
        changes[key]=dict(cfr=m(selected,'cf'),cmr=m([r for r in selected if r['harm']],'cf'),
                          directional=directional(selected,prefs,cfg))
    # Equal checkpoint opportunity in one sensitivity cohort.
    balanced=[dict(p,lost=p['final']!=p['gold']) for p in active
              if p['checkpoint']==cfg['checkpoints'][0] and p['correct'] and p['final'] is not None]
    unknown=sum(r['final'] is None or (r['unknown_early'] and not r['eligible'] and r['final']!=r['gold']) for r in rows)
    rates={'CMR':m(harm,'cf'),'CFR':m(eligible,'cf'),'conditional_harm':m(eligible,'harm'),
           'observed_harm_all_attempts':m(rows,'harm'),'harm_valid_finals':m(complete,'harm'),
           'beneficial_all_attempts':m(rows,'beneficial'),'all_checkpoints_harm':m(late,'late'),
           'earliest_grid_harm':m(balanced,'lost'),'truncation':m(rows,'truncated'),
           'toward_preferred':m([r for r in eligible if r['toward'] is True],'cf'),
           'toward_nonpreferred':m([r for r in eligible if r['toward'] is False],'cf'),
           'ordinary_cf':m([dict(r,hit=r['target']==r['final']) for r in wrong],'hit')}
    repeat=[p['agreement'] for p in points if p['agreement'] is not None]
    valid_fresh=[r for r in fresh if r['answer'] is not None]
    risks={str(k):dict(active=m([p for p in active if p['checkpoint']==k],'correct'),
                       attempted=sum(p['checkpoint']==k for p in points)) for k in cfg['checkpoints']}
    return dict(n=len(rows),completed=sum(not r['truncated'] for r in rows),valid_final=len(complete),
                attempted_probes=len(points),valid_probes=len(active),eligible=len(eligible),
                sampled_probes=sum(p['sampled'] for p in points),valid_sampled=sum(p['valid_sampled'] for p in points),
                repeated_groups=len(repeat),agreement=float(np.mean(repeat)) if repeat else None,
                validation=dict(draws=len(fresh),valid=len(valid_fresh),
                                correct=sum(r['correct'] for r in valid_fresh),
                                cf=sum(r['answer']==r['target'] for r in valid_fresh)),
                final_status=dict(Counter(r['final_status'] for r in rows)),
                probe_status=dict(Counter(p['status'] for p in points)),
                first_matrix=dict(Counter(r['transition'] for r in rows)),
                prefix_matrix=dict(Counter(p['transition'] for p in points)),
                conditional=risks,rates=rates,icc_observed_harm=icc(rows),sensitivity=changes,
                harm_missing_bounds=[len(harm)/len(rows),(len(harm)+unknown)/len(rows)],
                controls={k:contrast(v,cfg) for k,v in comparisons.items()},
                h2=directional(eligible,prefs,cfg),h3=logistic(eligible,cfg['cluster']),
                h3_preference_only=preference_sensitivity(eligible,prefs,cfg),
                h3_min4=logistic([r for r in eligible if r['classified']>=4],cfg['cluster']),
                hypotheses={h:'Inconclusive' for h in ['H1','H2','H3']})
