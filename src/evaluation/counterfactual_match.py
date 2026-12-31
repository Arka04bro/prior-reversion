from .controls import bank


def compare(items, rows, master):
    controls=bank(items,rows,master)
    comparisons={}
    for key in ['shuffled','numerical','frequency','ordinary']:
        obs=[]
        for r in rows:
            if r['harm']:
                x=controls[r['problem_id']][key]
                if x is not None:
                    obs.append(dict(pair_id=r['pair_id'],template_id=r['template_id'],
                                    trajectory=r['trajectory'],problem_id=r['problem_id'],
                                    actual=int(r['cf']),control=x if key=='ordinary' else int(x==r['final'])))
        comparisons[key]=obs
    return controls,comparisons
