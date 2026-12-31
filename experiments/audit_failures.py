"""Audit saved records without changing their labels or reading the gold answers."""
from pathlib import Path
import argparse
import json
import sys
import zipfile
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.answer_extraction import extract, boxes
from src.utils.checkpointing import fingerprint, write, digest


def records(source):
    source=Path(source)
    if source.is_dir():
        for group in ('forced','sampled','neutral','natural','fresh'):
            for p in sorted((source/group).glob('*.json')):
                yield group,p.name,json.loads(p.read_text(encoding='utf8'))
    else:
        with zipfile.ZipFile(source) as z:
            for name in sorted(z.namelist()):
                parts=Path(name).parts
                # Export has a bare root. A single enclosing folder is also accepted.
                if len(parts) not in (2,3) or not name.endswith('.json'):
                    continue
                group=parts[-2]
                if group in ('forced','sampled','neutral','natural','fresh'):
                    yield group,parts[-1],json.loads(z.read(name))


def audit(source):
    groups={}
    samples=[]
    for group,name,wrapped in records(source):
        record=wrapped['record']
        if wrapped['checksum']!=fingerprint(record):
            raise ValueError('Record checksum mismatch for '+name)
        raw=record.get('text','')
        final=record.get('final_text','')
        # A diagnostic counterfactual only. Censored records keep their original status.
        uncapped_answer,uncapped_status=extract(final,False)
        box=boxes(final)
        counts=groups.setdefault(group,Counter())
        counts['n']+=1
        counts['status_'+record['status']]+=1
        counts['stop_'+record.get('stop_reason','unknown')]+=1
        counts['truncated']+=bool(record['truncated'])
        counts['review']+=bool(record.get('review'))
        if group=='neutral':
            counts['label_'+record['label']]+=1
        counts['balanced_box_present']+=any(x is not None for x in box)
        counts['unclosed_box_present']+=any(x is None for x in box)
        counts['capped_but_parseable_if_censoring_ignored']+=record['truncated'] and uncapped_status=='valid'
        counts['invalid_with_duplicated_box_cue']+=record['status']!='valid' and final.count('\\boxed{')>1
        counts['contains_new_thinking_open']+='<think>' in raw
        counts['contains_thinking_close']+='</think>' in raw
        if (group in ('forced','sampled') and record['status']!='valid') or (group=='neutral' and record['review']):
            samples.append(dict(group=group,file=name,status=record['status'],
                truncated=record['truncated'],stop_reason=record.get('stop_reason'),
                label=record.get('label'),review=record.get('review'),tokens=len(record['tokens']),
                uncapped_diagnostic_status=uncapped_status,uncapped_diagnostic_answer=uncapped_answer,
                prompt_tail=record.get('prompt','')[-180:],raw_generated_text=raw,final_text=final,
                checksum=wrapped['checksum']))
    if not groups:
        raise ValueError('No generation records found. Provide the exported run ZIP or its extracted root.')
    return dict(source=str(Path(source).resolve()),
                archive_sha256=digest(Path(source).read_bytes()) if Path(source).is_file() else None,
                scope='Diagnostic only. Existing labels and censored outcomes are unchanged.',
                groups={k:dict(v) for k,v in groups.items()},flagged_records=samples)


def save_audit(source,out):
    result=audit(source)
    out=Path(out)
    write(out/'audit.json',result)
    lines=['# Smoke failure audit','',result['scope'],'',
           '| Arm | Records | Valid | Truncated | Review | Capped but parseable |',
           '|---|---:|---:|---:|---:|---:|']
    for group,c in result['groups'].items():
        lines.append(f"| {group} | {c['n']} | {c.get('status_valid',0)} | {c['truncated']} | {c['review']} | {c['capped_but_parseable_if_censoring_ignored']} |")
    lines+=['','## Inspection file','',
            'audit.json includes every failed probe and every neutral review case, with original generated text, constructed final text, stop reason, label and checksum. Its uncapped parse is a diagnostic counterfactual. It never changes an observed answer.','',
            'Review cases may reflect censoring, ambiguity, another interpretation, conflicting textual evidence or an answer without explicit textual confirmation. Count those causes separately before changing extraction.','',
            'Increasing probe length, stopping at a balanced box or accepting different output syntax changes the measurement operator. Calibrate those changes on this development smoke set and freeze them before held-out inference.']
    write(out/'audit.md','\n'.join(lines)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',help='Original results ZIP or extracted run folder')
    parser.add_argument('--out',default='outputs/failure_audit')
    args=parser.parse_args()
    print(save_audit(args.source,args.out)['groups'])
