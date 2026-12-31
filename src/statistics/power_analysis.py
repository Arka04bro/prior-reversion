"""Design simulation only. No simulated observations are written to empirical outputs."""
import numpy as np


def simulate(pairs,rollouts,p0,p1,rho,eligible=.5,reps=2000,seed=0):
    """Approximate two-sided paired risk-difference power under a shared beta random effect."""
    if not (0<p0<1 and 0<p1<1 and 0<=rho<1 and 0<eligible<=1):
        raise ValueError('Invalid design probabilities')
    from scipy.stats import t
    rng=np.random.default_rng(seed)
    shape=(reps,pairs)
    if rho:
        k=1/rho-1
        risk=rng.beta(p0*k,(1-p0)*k,size=shape)
    else:
        risk=np.full(shape,p0)
    # A linear mixture preserves the alternative marginal mean.
    alt=risk+(1-risk)*(p1-p0)/(1-p0) if p1>=p0 else risk*p1/p0
    a,b=[rng.binomial(rollouts,eligible,size=shape) for _ in range(2)]
    keep=(a*b)>0
    d=(rng.binomial(a,risk)/np.maximum(1,a)-rng.binomial(b,alt)/np.maximum(1,b))*keep
    n=keep.sum(1)
    mean=d.sum(1)/np.maximum(1,n)
    ss=(((d-mean[:,None])**2)*keep).sum(1)
    se=np.sqrt(ss/np.maximum(1,n*(n-1)))
    return float(np.mean((n>=10)&(se>0)&(np.abs(mean)>se*t.ppf(.975,np.maximum(1,n-1)))))
