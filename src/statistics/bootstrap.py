from collections import defaultdict
import numpy as np
from ..inference.behavioral_prior import wilson

INSUFFICIENT='insufficient evidence'


def interval(samples):
    return [float(x) for x in np.quantile(samples,[.025,.975])] if len(samples) else None


def cluster_values(rows,key,value):
    buckets=defaultdict(list)
    for r in rows:
        buckets[r[key]].append(float(value(r)))
    return np.array([(sum(v),len(v)) for v in buckets.values()],dtype=float).reshape(-1,2)


def bootstrap(rows,key,value,reps,seed):
    data=cluster_values(rows,key,value)
    n=len(data)
    if n<2:
        return None
    rng=np.random.default_rng(seed)
    sums=data[rng.integers(n,size=(reps,n))].sum(axis=1)
    return interval(sums[:,0]/sums[:,1])


def metric(rows,field,cfg):
    n=len(rows)
    x=sum(int(r[field]) for r in rows)
    key=cfg['cluster']
    clusters=len({r[key] for r in rows})
    event_clusters=len({r[key] for r in rows if r[field]})
    ok=clusters>=10 and event_clusters>=5 and min(x,n-x)>=5
    return dict(x=x,n=n,rate=x/n if n else None,clusters=clusters,event_clusters=event_clusters,
                ci=bootstrap(rows,key,lambda r:r[field],cfg['bootstrap'],cfg['seed']) if 0<x<n else None,
                wilson_iid_reference=wilson(x,n),status='exploratory' if ok else INSUFFICIENT)


def icc(rows,field='harm'):
    # One-way random effects method-of-moments estimator with unequal cluster sizes.
    a=cluster_values(rows,'pair_id',lambda r:r[field])
    n=a[:,1].sum()
    k=len(a)
    if k<2 or n<=k:
        return None
    p=a[:,0]/a[:,1]
    msw=(a[:,1]*p*(1-p)).sum()/(n-k)
    msb=(a[:,1]*(p-a[:,0].sum()/n)**2).sum()/(k-1)
    effective=(n-(a[:,1]**2).sum()/n)/(k-1)
    den=msb+(effective-1)*msw
    return float((msb-msw)/den) if den else None
