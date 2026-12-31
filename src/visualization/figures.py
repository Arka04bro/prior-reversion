"""Descriptive graphics. Undefined quantities stay missing."""
from collections import Counter,defaultdict
import numpy as np
from ..utils.checkpointing import read
from ..statistics.bootstrap import metric
from ..utils.seeds import seed


def render(root,stats,cfg,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read(root/'trajectories.json')
    points=read(root/'prefixes.json')
    prefs=read(root/'preferences.json')
    if not rows or not prefs:
        raise ValueError('No observations')
    out=root/'figures'
    out.mkdir(exist_ok=True)
    blue,red,slate='#126375','#b94428','#435467'
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.right':False,
                         'axes.spines.top':False,'axes.edgecolor':'#bccbd1','axes.labelcolor':slate,
                         'svg.fonttype':'none','pdf.fonttype':42,'axes.titleweight':'bold'})
    def canvas(title,size=(7,4)):
        fig,ax=plt.subplots(figsize=size,layout='constrained')
        ax.set_title(title,loc='left',pad=16)
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
        return fig,ax
    def save(name,foot):
        if fixture:
            foot='SYNTHETIC SOFTWARE TEST · '+foot
        fig.supxlabel(foot,fontsize=8,color=slate)
        for ext in ['pdf','svg','png']:
            fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    def dot(x,y,ci,color=blue):
        if y is None:
            return
        if ci:
            ax.vlines(x,*ci,color=color,lw=1.4)
        ax.scatter([x],[y],color=color,s=32,zorder=3)
    def empty():
        ax.text(.5,.5,'Insufficient observations',transform=ax.transAxes,ha='center',color=slate)
    def prob(label):
        ax.set_ylim(-.05,1.05)
        ax.set_ylabel(label)
    rates=stats['rates']
    cluster=cfg['cluster'].replace('_id','')
    foot=f'95% {cluster} bootstrap where estimable'
    fig,ax=canvas('Stop-now accuracy among active traces')
    ks=[k for k,v in stats['conditional'].items() if v['attempted']]
    for i,k in enumerate(ks):
        r=stats['conditional'][k]['active']
        dot(i,r['rate'],r['ci'])
    ax.set_xticks(range(len(ks)),[k+'\nn='+str(stats['conditional'][k]['active']['n']) for k in ks])
    ax.set_xlabel('Generated tokens at probe')
    prob('Correct fraction')
    if not ks:
        empty()
    save('01_budget',foot+' · Valid probes only. Cohort changes with budget.')
    fig,ax=canvas('First valid early probe to final answer',(5,4))
    mat=np.array([[stats['first_matrix'].get(a+'->'+b,0) for b in 'CW'] for a in 'CW'])
    ax.grid(False)
    ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(1,mat.max())*1.4)
    for i,j in np.ndindex(2,2):
        ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=16,
                color='white' if mat[i,j]>.75*mat.max() else slate)
    ax.set(xticks=[0,1],xticklabels=['Correct','Wrong'],yticks=[0,1],yticklabels=['Correct','Wrong'],
           xlabel='Final answer',ylabel='First early probe')
    save('02_matrix',f"Resolved n={mat.sum()} · Unresolved n={len(rows)-mat.sum()}")
    fig,ax=canvas('Excess counterfactual match rate')
    ax.axhline(0,color=slate,lw=1,ls='--')
    diffs=stats['controls']
    for i,v in enumerate(diffs.values()):
        dot(i,v['delta'],v['ci'])
    ax.set_xticks(range(4),[k.title()+'\nn='+str(v['n']) for k,v in diffs.items()])
    ax.set(xlim=(-.5,3.5),ylim=(-1.05,1.05),ylabel='CMR minus matched baseline')
    if not any(v['n'] for v in diffs.values()):
        empty()
    save('03_controls',foot+' · Each contrast uses its own matched cases.')
    fig,ax=canvas('Preference for the alternate constraint and failure risk')
    bins=defaultdict(list)
    for r in rows:
        if r['eligible'] and r['classified']:
            bins[np.searchsorted([-1,0,1],r['signed_strength'],side='right')].append(r)
    labels=['< −1','[−1, 0)','[0, 1)','≥ 1']
    for i in range(4):
        v=metric(bins[i],'cf',cfg)
        labels[i]+=f"\nn={v['n']}"
        dot(i,v['rate'],v['ci'])
    ax.set_xticks(range(4),labels)
    prob('Counterfactual failure risk')
    ax.set_xlabel('Signed smoothed log odds')
    if not any(bins.values()):
        empty()
    save('04_strength',foot+' · Excludes pairs without classified neutral samples.')
    fig,ax=canvas('Counterfactual failure risk by direction')
    groups=[rates[k] for k in ('toward_preferred','toward_nonpreferred')]
    for i,g in enumerate(groups):
        dot(i,g['rate'],g['ci'],[red,blue][i])
    prob('Counterfactual failure risk')
    ax.set_xlim(-.5,1.5)
    ax.set_xticks([0,1],[f"{s}\n{g['x']} / {g['n']}" for s,g in zip(['Preferred','Non-preferred'],groups)])
    if not sum(g['n'] for g in groups):
        empty()
    save('05_direction',foot+' · Pooled eligible trajectories. Ties omitted.')
    counts=Counter(r['problem_id'] for r in rows if r['harm'])
    values=sorted([counts[x] for x in {r['problem_id'] for r in rows}],reverse=True)
    fig,ax=canvas('How many problems account for the losses?')
    bars=Counter(values)
    ax.bar(list(bars),list(bars.values()),color=blue,width=.65)
    ax.set(xticks=range(cfg['rollouts']+1),xlabel='Harmful transitions per problem',ylabel='Number of problems')
    save('06_distribution',f'{len(values)} problems · Includes zero counts')
    fig,ax=canvas('Concentration of harmful transitions')
    if sum(values):
        ax.step(np.arange(len(values)+1)/len(values),np.r_[0,np.cumsum(values)]/sum(values),
                where='post',color=red)
        ax.plot([0,1],[0,1],ls='--',color=slate,lw=1)
    else:
        empty()
    prob('Cumulative fraction of losses')
    ax.set_xlabel('Fraction of problems, most losses first')
    save('07_concentration',f'{sum(values)} losses across {len(values)} problems · Dashed line denotes equal shares.')
    fig,ax=canvas('Probed answer paths and observed outcomes',(8,4.5))
    order=sorted(rows,key=lambda r:seed(cfg['seed'],'examples',r['trajectory']))
    chosen=[]
    for flag in ('cf','harm','beneficial'):
        x=next((r for r in order if r[flag] and r not in chosen),None)
        if x:
            chosen.append(x)
    chosen+= [r for r in order if r not in chosen][:6-len(chosen)]
    grid=[k for k in cfg['checkpoints'] if k<=cfg['max_tokens']]
    for i,r in enumerate(chosen):
        answers=[(grid.index(p['checkpoint']),p['answer']) for p in points if p['trajectory']==r['trajectory']]
        answers.append((len(grid),r['final']))
        ax.plot([x for x,_ in answers],[i]*len(answers),color='#c5d2d4',zorder=0)
        for x,a in answers:
            lab,color=('?',slate) if a is None else ('C',blue) if a==r['gold'] else ('CF',red) if a==r['target'] else ('W',slate)
            ax.text(x,i,lab,color=color,weight='bold',ha='center',va='center',backgroundcolor='white')
    ax.set(yticks=range(len(chosen)),yticklabels=[r['trajectory'] for r in chosen],
           xlim=(-.5,len(grid)+.5),ylim=(-.6,len(chosen)-.4),xlabel='Generated tokens')
    ax.set_xticks(range(len(grid)+1),list(map(str,grid))+['Final'])
    save('08_paths','Fixed hash within event types, then hash fill · C correct, CF counterfactual, W other, ? unresolved')
    fig,ax=canvas('Final response and probe diagnostics')
    categories=sorted(set(stats['final_status'])|set(stats['probe_status']))
    x=np.arange(len(categories))
    for i,key in enumerate(('final_status','probe_status')):
        ax.barh(x+.35*i,[stats[key].get(k,0) for k in categories],.32,color=[blue,red][i],label=['Final','Forced'][i])
    ax.set_yticks(x+.175,[k.replace('_',' ') for k in categories])
    ax.set_xlabel('Count')
    ax.legend(frameon=False)
    save('09_quality',f"{len(rows)} natural attempts · {len(points)} forced branches")
    fig,ax=canvas('Neutral responses favoring constraint A',(7,max(3,len(prefs)*.215+1.5)))
    for i,q in enumerate(prefs.values()):
        if q['P_A'] is not None:
            ax.hlines(i,*q['interval'],color=blue)
            ax.scatter(q['P_A'],i,color=blue,s=15)
    ax.set_yticks(range(len(prefs)),[f"{k}   {v['n_A']} / {v['n_A']+v['n_B']}" for k,v in prefs.items()],fontsize=8)
    ax.set(xlim=(-.03,1.03),xlabel='P(A | classified as A or B)')
    ax.axvline(.5,color=slate,ls='--',lw=1)
    save('10_preference','Wilson 95% intervals · Blank if no classified samples')
