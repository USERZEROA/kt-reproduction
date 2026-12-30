"""Recount the evidence using only the standard library. Never opens a fit or a dataset."""
import csv, hashlib, io, itertools, json, math, sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import timing

T=1e-6
NEED={'akt_shift1':'abd','simplekt_shift1':'b','dkt_bidir':'abd','keenkt_original':'ab',
      'keenkt_gatefix':'ab','keenkt_zpfix':'ab'}
REF={'akt_shift1':'akt','simplekt_shift1':'simplekt','dkt_bidir':'dkt',
     **{k:'keenkt_causal' for k in NEED if k.startswith('keenkt_')}}
CORE=['akt','akt_shift1','simplekt','simplekt_shift1','dkt','dkt_bidir']
KEEN=['keenkt_original','keenkt_gatefix','keenkt_zpfix','keenkt_causal']
CASES=[(d,k) for d,ks in [('assist2009',CORE+KEEN),('nips_task34',CORE),('assist2015',KEEN)] for k in ks]
CONDITIONS=list(itertools.product('012','01'))
def require(ok,msg):
    if not ok:
        raise ValueError(msg)
def read(path):
    with Path(path).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def csv_bytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()
def unique(rows,fields,expected):
    x={tuple(r[k] for k in fields.split()):r for r in rows}
    require(len(rows)==len(x) and set(x)==set(expected),'grid mismatch '+fields)
    return x
def numeric(s):
    x=float(s)
    require(math.isfinite(x) and 0<=x<=1,'probability difference out of range')
    return x
def bound(r,pre):
    n,h=int(r[pre+'_n']),int(r[pre+'_cross'])
    v=r[pre+'_max']
    require(0<=h<=n,'bad denominator')
    if n:
        require((numeric(v)>=T)==(h>0),'count and maximum disagree '+pre)
    else:
        require(v=='','zero denominator must have no maximum')
def mask_check(r):
    k,c=r['model'],r['check']
    if k not in NEED:
        role='history' if c=='c' else 'reference'
    elif c in NEED[k]:
        role='primary'
    elif c=='e':
        role='no_e_expected' if k=='simplekt_shift1' else 'separate'
    else:
        role='history' if c=='c' else 'additional'
    require(r['expectation']==role,'incorrect check role')
    require(r['max_selected'] in ('0','1'),'bad maximizer selection')
    for k in ('tensor','scored','excluded','effective'):
        bound(r,k)
    for suffix in ['_cross','_n']:
        require(int(r['tensor'+suffix])==int(r['scored'+suffix])+int(r['excluded'+suffix]),'mask partition')
    hi=max(numeric(r[k+'_max']) for k in ('scored','excluded') if r[k+'_max'])
    require(hi==numeric(r['tensor_max']),'inconsistent maximum')
    if int(r['max_selected']):
        require(hi==numeric(r['scored_max']),'selected argmax')
    else:
        require(hi==numeric(r['excluded_max']),'excluded argmax')
    require(0<=int(r['witness_pairs'])<=int(r['scored_pairs'])<=int(r['edited_pairs'])<=21,'bad row support')
    require(int(r['effective_n'])<=int(r['scored_n']) and int(r['effective_cross'])<=int(r['scored_cross']),'bad edit support')
    require(int(r['scored_pairs'])<=int(r['effective_n']) and int(r['witness_pairs'])<=int(r['effective_cross']),'edit counts')
    require((int(r['witness_pairs'])>0)==(int(r['effective_cross'])>0),'missing witness')
    require((int(r['scored_pairs'])>0)==(int(r['effective_n'])>0),'missing support')
    require(int(r['native_cross'])<=int(r['effective_n']) and int(r['native_cross'])>=0,'native support')
    if int(r['effective_n']):
        require((numeric(r['native_max'])>=T)==(int(r['native_cross'])>0),'native comparison')
        require(numeric(r['effective_max'])<=numeric(r['scored_max']),'selected maximum')
    else:
        require(r['native_max']=='','unsupported native maximum')
    require(0<=int(r['cross_disagreements'])<=int(r['effective_n']),'disagreement support')
    require(abs(int(r['native_cross'])-int(r['effective_cross']))<=int(r['cross_disagreements']),'discordance count')
def recreate(root):
    out=[]
    require(read(root/'design.csv')==[dict(dataset='ASSISTments',year='2009',fold='0',seed='3407',
        order='file',batch_size='16',planned_batches='20',cuts_per_row='3')],'design mismatch')
    summary={'analysis':'post hoc','controls':len([k for d,k in CASES if k in NEED]),'conditions':len(CONDITIONS)}
    grid=[(ds,k,i,u,c) for ds,k in CASES for i,u in CONDITIONS for c in 'abcde']
    fields='profile model seed rerand check'
    scores={}
    arch=unique(read(root/'archive.csv'),fields,grid)
    for key,r in arch.items():
        ds,k,i,u,c=key
        require(r['scored_status']=='unknown','archive has no per-position mask evidence')
        require(int(r['primary'])==int(c in NEED.get(k,'')),'archive expectation')
        require(int(r['expected_e'])==int(c=='e' and k in NEED and k!='simplekt_shift1'),'separate e')
        valid=int(r['tensor_n'])>0 and numeric(r['repeat_max'])<T
        require((numeric(r['tensor_max'])>=T)==(r['tensor_status']=='cross'),'archive threshold')
        scores['archive',key]=None if not valid else int(numeric(r['tensor_max'])>T if c=='c' else r['tensor_status']=='cross')
    summary['historically_localized']=sum(all(arch[d,k,i,u,c]['scored_status']!='unknown'
           for i,u in CONDITIONS for c in NEED[k]) for d,k in CASES if k in NEED)
    versions=['archive']
    for version in ['original','candidate']:
        xy=unique(read(root/(version+'.csv')),fields+' batch',[x+(b,) for x in grid for b in '12'])
        for r in xy.values():
            mask_check(r)
        for key in grid:
            rows=[xy[key+(b,)] for b in '12']
            for typ in ('tensor','scored','native'):
                n=sum(int(r['tensor_n' if typ=='tensor' else 'effective_n']) for r in rows)
                h=sum(int(r[{'tensor':'tensor_cross','scored':'effective_cross','native':'native_cross'}[typ]]) for r in rows)
                good=all(numeric(r['repeat'])<T and numeric(r['readout_gap'])<=T for r in rows)
                if key[-1]=='c':
                    col={'tensor':'tensor_max','scored':'effective_max','native':'native_max'}[typ]
                    h=sum(bool(r[col]) and numeric(r[col])>T for r in rows)
                scores[version+'_'+typ,key]=int(h>0) if n and good else None
        versions.extend(version+'_'+typ for typ in ('tensor','scored','native'))
        summary[version+'_maxima_excluded']=sum(int(r['max_selected'])==0 and int(r['tensor_cross'])>0 for r in xy.values())
        summary[version+'_class_differences']=sum(int(r['cross_disagreements']) for r in xy.values())
        summary[version+'_max_readout_gap']=max(numeric(r['readout_gap']) for r in xy.values())
        summary[version+'_max_repeat']=max(numeric(r['repeat']) for r in xy.values())
        summary[version+'_expected_batch_records']=sum(r['expectation']=='primary' for r in xy.values())
        summary[version+'_expected_excluded_maxima']=sum(r['expectation']=='primary' and int(r['max_selected'])==0
                and int(r['tensor_cross'])>0 for r in xy.values())
        aug=read(root/(version+'_augmentation.csv'))
        require(len(aug)==1 and 0<=int(aug[0]['changed'])<=int(aug[0]['first_two_entries']),'augmentation view')
        bound(aug[0],'eval')
        summary[version+'_augmentation']={k:float(v) if k=='eval_max' else int(v) for k,v in aug[0].items()}
    summary['synthetic_byte_agreement']=(root/'original.csv').read_bytes()==(root/'candidate.csv').read_bytes()
    summary['synthetic_class_differences']=sum(scores['candidate_native',k]!=scores['original_native',k] for k in grid)
    summary['planned_expected']=sum(len(NEED.get(k,''))*6 for d,k in CASES)
    for view in versions:
        a={}
        def get(d,k,i,u,c):
            return scores[view,(d,k,i,u,c)]
        def passes(d,k,i,u):
            return all(get(d,k,i,u,c)==int(c=='c') for c in 'abcde')
        for ds,k in CASES:
            xs=[get(ds,k,i,u,c) for i,u in CONDITIONS for c in NEED.get(k,'')]
            hits={c:sum(get(ds,k,i,u,c)==1 for i,u in CONDITIONS) for c in 'abcde'}
            blanks=sum(get(ds,k,i,u,c) is None for i,u in CONDITIONS for c in 'abcde')
            matched=sum(passes(ds,REF.get(k,k),i,u) for i,u in CONDITIONS)
            if k in NEED:
                clean=[get(ds,k,i,u,c) for i,u in CONDITIONS if passes(ds,REF[k],i,u) for c in NEED[k]]
                status='miss' if 0 in xs else ('unmeasured' if None in xs else 'detected')
            else:
                clean=[]
                status='reference_ok' if matched==6 else 'reference_incomplete_or_failed'
            row=dict(view=view,profile=ds,model=k,required=NEED.get(k,'reference'),planned=len(xs),met=xs.count(1),
                     missed=xs.count(0),unmeasured=xs.count(None),reference_conditions_passing=matched,
                     with_passing_reference=len(clean),met_with_passing_reference=clean.count(1),**hits,
                     missing_all_checks=blanks,status=status)
            out.append(row)
            a[ds,k]=row
        summary[view]=dict(complete=sum(x['status']=='detected' for x in a.values()),
             witnesses=sum(x['met'] for x in a.values()),unmeasured=sum(x['unmeasured'] for x in a.values()),
             misses=sum(x['missed'] for x in a.values()),refs=sum(x['status']=='reference_ok' for x in a.values()),
             separate_e=sum(r['e'] for (d,k),r in a.items() if k in NEED and k!='simplekt_shift1'),
             extra_e=sum(r['e'] for (d,k),r in a.items() if k=='simplekt_shift1'),
             eligible_with_reference=sum(r['with_passing_reference'] for r in a.values()),
             detected_with_reference=sum(r['met_with_passing_reference'] for r in a.values()))
    trained=unique(read(root/'validation.csv'),'model check',itertools.product(CORE[:2]+KEEN,
             ['a','b','c','d','e','b_first','b_later','b_alone','b_end_full','b_end_padded']))
    support=read(root/'support.csv')
    require(len(support)==1,'fold scope')
    sp={k:int(v) for k,v in support[0].items()}
    require(sp['rows']==sp['full']+sp['padded']==min(320,sp['fold_rows']) and sp['batches']==(sp['rows']+15)//16,'row denominator')
    require(sp['eligible']*3==sp['draws'] and 0<sp['selected']<=sp['fold_selected'],'draw denominator')
    summary['support']=sp
    summary['trained']={}
    for model in CORE[:2]+KEEN:
        def v(c,k):
            return int(trained[model,c][k])
        for c in 'abcde':
            require(v(c,'cuts')==sp['draws'],'cut count')
        require(v('b_alone','cuts')<=sp['batches'] and v('b_end_full','cuts')==sp['full'] and
                v('b_end_padded','cuts')==sp['padded'],'additional scope')
        for name in ('valid_n','valid_cross','scored_n','scored_cross'):
            require(v('b',name)==v('b_first',name)+v('b_later',name),'sibling partition')
        cross=''.join(c for c in 'abde' if trained[model,c]['status']=='cross')
        bad=[c for c in 'abcde' if trained[model,c]['status'] not in ('cross','below')]
        summary['trained'][model]=dict(crossings=cross or 'none',incomplete=''.join(bad) or 'none',
                responsive=trained[model,'c']['status']=='cross' and numeric(trained[model,'c']['scored_max'])>T,own=v('b_alone','cross_pairs'),
                own_n=v('b_alone','paired'),b_hits=v('b','scored_cross'),b_n=v('b','scored_n'))
    for r in trained.values():
        for name in ['valid','scored','interior','excluded']:
            bound(r,name)
        for label in ['n','cross']:
            require(int(r['valid_'+label])==int(r['scored_'+label])+int(r['excluded_'+label]),'validation partition')
            require(int(r['interior_'+label])<=int(r['scored_'+label]),'ambiguous boundaries')
        require(0<=int(r['cross_pairs'])<=int(r['paired'])<=int(r['changed'])<=int(r['cuts']),'pair count')
        require(0<=int(r['batches_cross'])<=int(r['batches'])<=sp['batches'],'batch count')
        require(int(r['batches_cross'])<=int(r['cross_pairs'])<=int(r['scored_cross']),'crossing support')
        require(int(r['batches'])<=int(r['paired'])<=int(r['scored_n']),'comparison support')
        require((int(r['batches_cross'])>0)==(int(r['scored_cross'])>0),'missing crossing')
        require(0<=int(r['adapter_cross'])<=int(r['scored_n']) and
            abs(int(r['adapter_cross'])-int(r['scored_cross']))<=int(r['classification_differences'])<=int(r['scored_n']),'bad paired classifications')
        bad=numeric(r['repeat_max'])>=T or numeric(r['readout_max'])>T or int(r['classification_differences'])>0
        require(bad==bool(int(r['invalid_batches'])),'status guard')
        status='invalid' if bad else 'unmeasured' if not int(r['paired']) else ('cross' if int(r['scored_cross']) else 'below')
        require(status==r['status'],'native decision')
    summary['readout_max']=max(numeric(r['readout_max']) for r in trained.values())
    summary['repeat_max']=max(numeric(r['repeat_max']) for r in trained.values())
    cache=unique(read(root/'cache.csv'),'dataset version trend mode',
          itertools.product(['assist2009','assist2017'],['official','shortcut_free'],['precomputed','recompute'],['as_built','rerandomised']))
    for r in cache.values():
        require(int(r['conditions'])==3 and 0<=int(r['detected'])<=int(r['exposed']) and r['position_verified']=='unknown','cache support')
    summary['cache']={m:{k:[int(cache['assist2017','official',k,m][c]) for c in ('detected','exposed')]
               for k in ('precomputed','recompute')} for m in ('as_built','rerandomised')}
    coverage=unique(read(root/'coverage.csv'),'dataset',[('assist2009',),('nips_task34',)])
    for r in coverage.values():
        require(0<=int(r['same_implementation'])<=int(r['native'])<=int(r['audited']),'library denominator')
        require(int(r['native'])-int(r['same_implementation'])==len(r['different'].split()),'implementation difference')
    early=read(root/'earlier_validation.csv')
    require(len(early)==len(set((r['dataset'],r['version'],r['check']) for r in early))==16,'earlier probes')
    return {'summary.json':(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode(),
            'pairs.csv':csv_bytes(out),'timing.json':(json.dumps(timing.run(),sort_keys=True,indent=2)+'\n').encode()}
def verify(root):
    lines=(root/'SHA256SUMS').read_text().splitlines()
    hashes={s.split('  ')[1]:s.split('  ')[0] for s in lines}
    actual={p.name for p in root.iterdir() if p.is_file() and p.name!='SHA256SUMS'}
    require(len(hashes)==len(lines) and actual==set(hashes),'file inventory')
    for f,h in hashes.items():
        p=root/f
        require(not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,'digest mismatch '+f)
    for name,b in recreate(root).items():
        require((root/name).read_bytes()==b,'recount mismatch '+name)
if __name__=='__main__':
    verify(HERE)
    print('PASS - aggregate grids, masked witnesses, validation support, timing controls and file hashes')
