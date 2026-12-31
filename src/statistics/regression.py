import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .bootstrap import INSUFFICIENT


def logistic(rows,cluster):
    """Exploratory association conditional on eligibility, sandwich SE by cluster."""
    rows=[r for r in rows if r['classified'] and r['length'] is not None]
    y=np.array([float(r['cf']) for r in rows])
    ids=sorted({r[cluster] for r in rows})
    fail=dict(status=INSUFFICIENT,n=len(rows),events=int(y.sum()),clusters=len(ids))
    if (len(ids)<20 or min(y.sum(),len(y)-y.sum())<30 or
            len({r[cluster] for r in rows if r['cf']})<10):
        return fail
    x=np.array([[1,r['signed_strength'],np.log1p(r['length'])] for r in rows])
    x[:,2]-=x[:,2].mean()
    if np.linalg.matrix_rank(x)<3:
        return fail
    def loss(b):
        return np.logaddexp(0,x@b).sum()-y@(x@b)
    fit=minimize(loss,np.zeros(3),method='BFGS',jac=lambda b:x.T@(expit(x@b)-y))
    if not fit.success or np.max(np.abs(fit.x))>10:
        return fail
    p=expit(x@fit.x)
    h=x.T@((p*(1-p))[:,None]*x)
    if np.linalg.cond(h)>1e6:
        return fail
    inv=np.linalg.inv(h)
    scores=np.array([x[[r[cluster]==j for r in rows]].T@(y-p)[[r[cluster]==j for r in rows]] for j in ids])
    v=inv@scores.T@scores@inv*len(ids)/(len(ids)-1)
    if not np.isfinite(v).all() or np.min(np.diag(v))<=0:
        return fail
    se=float(np.sqrt(v[1,1]))
    b=float(fit.x[1])
    if se>3:
        return fail
    return dict(status='exploratory',n=len(rows),events=int(y.sum()),clusters=len(ids),
                beta=b,odds_ratio=float(np.exp(b)),ci_beta=[b-1.96*se,b+1.96*se],se=se)


def preference_sensitivity(rows,prefs,cfg):
    """Measurement uncertainty only. One shared Jeffreys draw per pair in each refit."""
    if logistic(rows,cfg['cluster'])['status']==INSUFFICIENT:
        return dict(status=INSUFFICIENT)
    rng=np.random.default_rng(cfg['seed'])
    slopes=[]
    for _ in range(200):
        p={k:rng.beta(v['n_A']+.5,v['n_B']+.5) for k,v in prefs.items()}
        logit={k:np.log(np.clip(v,1e-12,1-1e-12))-np.log1p(-np.clip(v,1e-12,1-1e-12))
               for k,v in p.items()}
        draw=[dict(r,signed_strength=logit[r['pair_id']]*(1 if r['side']=='B' else -1)) for r in rows]
        fit=logistic(draw,cfg['cluster'])
        if fit['status']=='exploratory':
            slopes.append(fit['beta'])
    ok=len(slopes)>=180
    return dict(status='exploratory' if ok else INSUFFICIENT,successful=len(slopes),attempted=200,
                slope_range=np.quantile(slopes,[.025,.975]).tolist() if ok else None)
