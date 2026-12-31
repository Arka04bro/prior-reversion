import numpy as np
from .bootstrap import cluster_values, bootstrap, INSUFFICIENT


def contrast(obs,cfg):
    diff=lambda r:r['actual']-r['control']
    pair=cluster_values(obs,'pair_id',diff)
    n=len(obs)
    d=pair[:,0]
    informative=int(np.count_nonzero(d))
    enough=informative>=8 and len(pair)>=10
    p=None
    if enough:
        rng=np.random.default_rng(cfg['seed'])
        signs=rng.choice([-1,1],(cfg['permutations'],len(pair)))
        p=(1+int((np.abs(signs@d)>=abs(d.sum())-1e-12).sum()))/(len(signs)+1)
    return dict(n=n,actual=sum(r['actual'] for r in obs),control=sum(r['control'] for r in obs),
                delta=float(d.sum()/n) if n else None,informative_pairs=informative,
                ci=bootstrap(obs,cfg['cluster'],diff,cfg['bootstrap'],cfg['seed']) if informative else None,
                permutation_p=p,status='exploratory' if enough else INSUFFICIENT)
