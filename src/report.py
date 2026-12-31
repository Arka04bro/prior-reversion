def fmt(v):
    if v is None:
        return 'unavailable'
    if isinstance(v,list):
        return ' to '.join(fmt(x) for x in v)
    return f'{v:.4f}' if isinstance(v,float) else str(v)


def report(cfg, validation, stats=None, model=None):
    status='Inconclusive' if stats else 'Not tested'
    lines=['# Prior reversion in long-chain reasoning','',
           '## Research question','',
           'After a correct stop-now answer, does a wrong final answer disproportionately solve the alternative version of the same problem? Does an independently elicited preference predict the direction?','',
           '## Hypotheses','',
           '| Hypothesis | Classification |','|---|---|',
           f'| H1 · More counterfactual matches than matched controls | {status} |',
           f'| H2 · More failures toward the preferred constraint | {status} |',
           f'| H3 · Greater preference for the alternative predicts failure risk | {status} |',
           '| H4 · Cross-model reversal | Not tested |','| H5 · Contextual priming | Not tested |',
           '| H6 · Recall versus application | Not tested |','',
           '## Setup and mathematical validation','',
           f"{validation['problems']} problems in {validation['pairs']} pairs across five categories passed analytic and enumerative checks. The {validation['templates']} templates split into 15 development and 10 held out. {validation['off_by_one_pairs']} pairs have a unit gap.",'',
           f"Profile **{cfg['profile']}** selects {cfg['pairs']} pairs. Planned model is {cfg['model']} with {cfg['backend']}, precision {cfg['precision']} and quantization {cfg['quantization']}. Temperature {cfg['temperature']}, top-p {cfg['top_p']}. Each neutral question gets {cfg['neutral_samples']} samples. Each specified problem gets {cfg['rollouts']} rollouts capped at {cfg['max_tokens']} new tokens.",'',
           'A correct early probe is the first valid correct forced answer through 2,048 tokens. The branch closes reasoning on a copy of the prefix. The primary natural outcome requires a complete, uniquely scored final response.','',
           '## Results','']
    if not stats:
        lines+=['**NOT RUN** — Local execution was limited to CPU validation. There are zero collected trajectories, zero collected neutral responses and zero valid prefix probes. No model weights were loaded for an experiment.','',
                '| Measurement | Status |','|---|---|',
                *[f'| {label} | NOT RUN |' for label in [
                    'Neutral preference, ambiguity and review rates','Harmful changes and beneficial corrections',
                    'Counterfactual matches, CMR and CFR','Shuffled, numeric, frequency and ordinary comparisons',
                    'Confidence intervals, permutation tests and fitted associations',
                    'Repeated probes and fresh continuations','Truncation and extraction diagnostics']],
                '','The absence of observations supplies no evidence for or against H1–H3. No empirical figures were produced.']
    else:
        r=stats['rates']
        lines+=[f"Loaded {model['model']} at revision {model['revision']} in {model['dtype']}. See model.json for tokenizer revision.",'',
                f"{stats['completed']} of {stats['n']} trajectories ended below the length cap or with EOS. {stats['valid_final']} scored finals, {stats['valid_probes']} valid forced probes out of {stats['attempted_probes']} and {stats['eligible']} eligible trajectories.",'',
                f"Observed {r['conditional_harm']['x']} harmful changes, {r['beneficial_all_attempts']['x']} beneficial corrections and {r['CMR']['x']} counterfactual matches.",'',
                '| Metric | Count | Estimate | Cluster 95% interval | Status |','|---|---:|---:|---|---|']
        for name,v in r.items():
            lines.append(f"| {name.replace('_',' ')} | {v['x']}/{v['n']} | {fmt(v['rate'])} | {fmt(v['ci'])} | {v['status']} |")
        lines+=['','### Matched comparisons','',
                '| Comparison | Cases | Observed sum | Control sum | Difference | 95% interval | Exploratory p | Status |',
                '|---|---:|---:|---:|---:|---|---:|---|']
        for k,d in {**stats['controls'],'H2 paired risks':stats['h2']}.items():
            lines.append(f"| {k} | {d['n']} | {fmt(d['actual'])} | {fmt(d['control'])} | {fmt(d['delta'])} | {fmt(d['ci'])} | {fmt(d['permutation_p'])} | {d['status']} |")
        lines+=['','Ordinary controls use same-problem fractions. H2 sums risks over pairs with both arms. All other rows count harmful trajectories with a matched comparator. See controls.json for the ordinary denominators.','',
                f"Probe agreement averaged {fmt(stats['agreement'])} over {stats['repeated_groups']} repeat groups. Fresh validation yielded {stats['validation']['correct']} correct of {stats['validation']['valid']} scored draws, from {stats['validation']['draws']} attempts.",'',
                f"Observed pair ICC for recorded harm was {fmt(stats['icc_observed_harm'])}. Conservative missing-outcome bounds for harm were {fmt(stats['harm_missing_bounds'])}.",'',
                f"H3 regression status is {stats['h3']['status']}. Log odds slope {fmt(stats['h3'].get('beta'))}, cluster interval {fmt(stats['h3'].get('ci_beta'))}.",'',
                'Classifications remain inconclusive pending review of control coverage, exclusion patterns and sensitivity to preference uncertainty. See statistics.json for the full audit.']
    lines+=['','## Limitations and evidence against prior reversion','',
            'Probe noise, default readings of underspecified wording, arithmetic slips, selection of long survivors and length censoring can produce the same pattern. Some items may finish before the first checkpoint. The ten unit-gap pairs are especially vulnerable to simple counting mistakes. A match cannot establish which rule was applied.','']
    if stats:
        adverse=[k for k,d in stats['controls'].items() if d['delta'] is not None and d['delta']<=0]
        available=any(d['delta'] is not None for d in stats['controls'].values())
        lines+=['No matched-control contrasts are available.' if not available else
                'Observed comparisons with no positive match excess include '+', '.join(adverse)+'.' if adverse else
                'Available controls have positive point contrasts. Missing or underpowered comparisons cannot establish an excess.',
                f"The paired preferred-direction difference is {fmt(stats['h2']['delta'])}. The preference-only sensitivity range is {fmt(stats['h2'].get('preference_only_interval'))}.",'']
    lines+=['Equal or higher ordinary or placebo match rates, reversals of the predicted direction, or loss of an effect after excluding unstable probes would weaken the account. This observational design cannot isolate the causal effect of extra reasoning.','',
            '## Recommended next experiment','',
            ('Run the five-pair GPU smoke test and inspect every unresolved or ambiguous response before starting the pilot.' if not stats else
             'Audit extraction and active checkpoint coverage by template, then size an independent replication using observed event and censoring rates.'),
            ' Freeze any revised rules under a new configuration. Defer mitigation and mechanistic claims.']
    return '\n'.join(lines)+'\n'
