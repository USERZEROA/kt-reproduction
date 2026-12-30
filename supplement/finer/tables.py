"""Export only aggregate tables from a private work directory."""
from pathlib import Path
import argparse, csv, json
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,records):
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
def build(work,target):
    source=work/'out'
    target.mkdir()
    lookup=load(source/'lookups.json')
    fits=load(source/'training.json')
    tested=load(source/'scores.json')
    pairs=load(source/'paired.json')
    intervals=load(source/'intervals.json')
    rows=[]
    changes=[]
    for split in ('train','valid','test'):
        obj=lookup[split]
        for view in ('main','all','later'):
            x=obj['views'][view]
            for arm in ('reuse','historical','adapter'):
                rows.append(dict(split=split,view=view,arm=arm,chunks_in_file=obj['chunks'],sequences_in_file=obj['sequences'],
                                 **{k:x[k] for k in ('n','positive','exposed','fired','slots')},**x[arm]))
            for contrast in ('reuse_adapter','historical_adapter','reuse_historical'):
                c=x[contrast]
                u,v=contrast.split('_')
                changes.append(dict(split=split,view=view,contrast=contrast,n=x['n'],
                                    **dict(zip(['frequency','probability','depth','node','guard'],c['changed'],strict=True)),
                                    **{k:c[k] for k in ['any','fired','exposed_not_fired','unexposed','both','left','right','neither']},
                                    complete_array_digest_match=obj['arrays'][u]==obj['arrays'][v]))
    dump(target/'support.csv',rows)
    dump(target/'lookup.csv',changes)
    epochs=[]
    for arm,v in fits.items():
        for ep in v['epochs']:
            i=ep['epoch']
            epochs.append(dict(fit=arm,epoch=i,validation_auc=ep['valid'],selected=i==v['best_epoch'],
                               matched_start=v['init']==fits['reuse']['init']==fits['adapter']['init'],
                               matched_inputs=fits['reuse']['epochs'][i-1]['order']==fits['adapter']['epochs'][i-1]['order']))
    dump(target/'selection.csv',epochs)
    dump(target/'scorer.csv',[dict(model=k,**v['check']) for k,v in tested.items()])
    cond=[]
    strat=[]
    differences=[]
    for view in ('main','all','later'):
        for pat,g in pairs[view]['conditional'].items():
            for name,count in g['correct'].items():
                cond.append(dict(view=view,pattern='b'+pat,model=name,n=g['n'],sequences=g['sequences'],positive=g['positive'],
                                 correct=count,accuracy=count/g['n'] if g['n'] else None))
        for group,g in pairs[view]['strata'].items():
            for name,sc in g['metrics'].items():
                strat.append(dict(view=view,group=group,model=name,**sc,exposed=g['exposed'],fired=g['fired']))
            for name,di in g['comparisons'].items():
                differences.append(dict(view=view,group=group,contrast=name,**di))
    dump(target/'conditions.csv',cond)
    dump(target/'subgroups.csv',strat)
    dump(target/'probabilities.csv',differences)
    dump(target/'intervals.csv',[dict(view=k,**v) for k,v in intervals.items()])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('target',type=Path)
    a=p.parse_args()
    build(a.work,a.target)
