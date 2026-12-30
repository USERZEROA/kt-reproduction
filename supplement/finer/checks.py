"""Offline integrity and internal-consistency checks. Standard library only."""
import hashlib, json, csv, math, sys, itertools
from pathlib import Path
D=Path(__file__).resolve().parent
def doc(name):return json.loads((D/name).read_text(encoding='utf-8'))
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def idx(name,keys,n):
    a=rows(name)
    b={tuple(v[k] for k in keys.split()):v for v in a}
    if len(a)!=len(b) or n!=len(a):raise ValueError('Table shape '+name)
    return b
def close(a,b):
    if not math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=1e-11):raise ValueError('Numeric disagreement')
def census():
    arms=['reuse','historical','adapter']
    views=['main','all','later']
    support=idx('support','split view arm',27)
    delta=idx('lookup','split view contrast',27)
    for split,view,arm in itertools.product(['train','valid','test'],views,arms):
        s=support[split,view,arm]
        n=int(s['n'])
        assert n>=int(s['exposed'])>=int(s['fired'])>=0
        assert 4*n==int(s['slots'])>=int(s['zero'])>=int(s['affected'])
        assert int(s['zero'])>=int(s['zero_exposed'])>=int(s['zero_fired'])
    for (split,view,pair),v in delta.items():
        x,y=pair.split('_')
        a,b=[support[split,view,k] for k in [x,y]]
        assert int(v['n'])==sum(int(v[j]) for j in ['both','left','right','neither'])
        assert int(v['any'])==sum(int(v[j]) for j in ['fired','exposed_not_fired','unexposed'])
        assert int(v['both'])+int(v['left'])==int(a['affected'])
        assert int(v['both'])+int(v['right'])==int(b['affected'])
        counts=[int(v[j]) for j in ['frequency','probability','depth','node','guard']]
        assert max(counts)<=int(v['any'])<=sum(counts)
        if v['complete_array_digest_match']=='True':assert int(v['any'])==0
    refs=idx('archive','version',5)
    for kind,arm in [('official','reuse'),('fixed','historical')]:
        for col in ['zero','slots']:
            assert int(refs[kind,][col])==sum(int(support[split,'all',arm][col]) for split in ['train','valid','test'])
    sel=idx('selection','fit epoch',50)
    for arm in ['reuse','adapter']:
        history=[sel[arm,str(i)] for i in range(1,26)]
        assert all(r['matched_start']==r['matched_inputs']=='True' for r in history)
        assert [r for r in history if r['selected']=='True']==[max(history,key=lambda x:float(x['validation_auc']))]
    sc=idx('scorer','model',6)
    sub=idx('subgroups','view group model',144)
    cond=idx('conditions','view pattern model',216)
    prob=idx('probabilities','view group contrast',168)
    ci=idx('intervals','view',3)
    for (model,),r in sc.items():
        assert r['q']==r['qa']==r['features']==r['filtered']=='True'
        aggregate=sub['main','any',model]
        close(r['native'],aggregate['auc'])
        close(r['native_auc_error'],0)
        close(r['native_accuracy_error'],int(aggregate['correct'])/int(aggregate['n'])-float(r['native_acc']))
        assert r['positions']==aggregate['n'] and r['native_correct']==aggregate['correct']
        assert 0<=int(r['moved'])<=int(r['unequal'])<=int(r['positions'])
        assert 0<=int(r['flip'])<=int(r['unequal'])
        assert 0<=float(r['mae'])<=float(r['maximum'])<=1
        assert r['prob'] in ('True','False')
        if r['prob']=='True':assert int(r['aux_prefix_unequal'])==0
        assert r['logit_check']=='True'
        for prefix in ['aux_native_','aux_prefix_']:
            assert 0<=int(r[prefix+'moved'])<=int(r[prefix+'unequal'])<=int(r['positions'])
            assert 0<=int(r[prefix+'flip'])<=int(r[prefix+'unequal'])
            assert 0<=float(r[prefix+'mae'])<=float(r[prefix+'maximum'])<=1
        assert int(r['failed_batches'])<=int(r['batches'])
        assert (int(r['failed_batches'])==0)==(int(r['aux_native_unequal'])==0)
        assert r['filtered_auxiliary_assertion']==('PASS' if int(r['failed_batches'])==0 else 'FAIL')
        assert abs(int(r['aux_native_unequal'])-int(r['aux_prefix_unequal']))<=int(r['unequal'])<=int(r['aux_native_unequal'])+int(r['aux_prefix_unequal'])
        if int(r['aux_native_unequal'])==0:close(r['auxiliary_auc'],r['native'])
        if int(r['aux_prefix_unequal'])==0:close(r['auxiliary_auc'],r['prefix_auc'])
        assert abs(int(r['prefix_correct'])-int(r['native_correct']))<=int(r['flip'])
        close(r['prefix_accuracy'],int(r['prefix_correct'])/int(r['positions']))
        close(r['accuracy_error'],float(r['prefix_accuracy'])-float(r['native_acc']))
        close(r['auc_error'],float(r['prefix_auc'])-float(r['native']))
        criterion=r['prob']=='True' and abs(float(r['auc_error']))<1e-10
        assert r['original_assertion']==('PASS' if criterion else 'FAIL')
        assert int(r['batches'])==int(support['test','all','reuse']['chunks_in_file'])//32
        for view in views:
            s=sub[view,'any',model]
            for col in ['n','positive','exposed','fired']:
                assert s[col]==support['test',view,'reuse'][col]
            for groups in [['fired','exposed_unfired','unexposed'],['zero_YY','zero_YN','zero_NY','zero_NN']]:
                for col in ['n','positive','correct','exposed','fired']:
                    assert int(s[col])==sum(int(sub[view,g,model][col]) for g in groups)
            for pat in ['00','01','10','11']:
                base=cond[view,'b'+pat,model]
                for col in ['n','positive','correct']:
                    assert int(base[col])==sum(int(cond[view,'b'+pat+i,model][col]) for i in '01')
            for col,pats in [('exposed',['00','11']),('fired',['000','111'])]:
                assert int(s[col])==sum(int(cond[view,'b'+pat,model]['n']) for pat in pats)
    for r in cond.values():
        n=int(r['n'])
        assert 0<=int(r['correct'])<=n and 0<=int(r['sequences'])<=n
        if n:close(r['accuracy'],int(r['correct'])/n)
        else:assert r['accuracy']==''
    for (view,group,pair),r in prob.items():
        assert int(r['n'])>=int(r['unequal'])>=int(r['moved'])>=0
        l,h=pair.split('-')
        assert sub[view,group,l]['n']==sub[view,group,h]['n']==r['n']
        if r['unequal']=='0':assert sub[view,group,l]['auc']==sub[view,group,h]['auc']
    for view in views:
        r=ci[view,]
        assert int(r['draws'])==2000 and 0<=int(r['omitted'])<2000
        assert float(r['lower'])<=float(r['upper'])
        close(r['points'],100*(float(sub[view,'any','reuse_reuse']['auc'])-float(sub[view,'any','adapter_adapter']['auc'])))
    cross=doc('crosscheck.json')
    for split in ('train','valid','test'):
        for pair in ('reuse_adapter','historical_adapter'):
            part=cross[split][pair]
            assert part['valid']==int(delta[split,'all',pair]['any'])
            assert 0<=part['padded']<=part['padding']
            q=support[split,'all','reuse']
            assert part['padding']==200*int(q['chunks_in_file'])-int(q['n'])
    failure=doc('first.json')
    original={x['field']:x for x in failure}
    assert len(failure)==len(original)==20
    assert original['prob']['original'] is False and abs(original['auc_error']['original'])>=1e-10
    for k,r in original.items():
        assert (r['original']==r['recovered'])==r['equal']
        if k in sc['reuse_reuse',]:
            value=sc['reuse_reuse',][k]
            if isinstance(r['recovered'],bool):assert value==str(r['recovered'])
            else:close(value,r['recovered'])
        else:
            view,field=k.split('_',1)
            actual=sub[view,'any','reuse_reuse'][field]
            if view=='main' and field in ('correct','auc'):
                actual=sc['reuse_reuse',]['prefix_'+field]
            close(actual,r['recovered'])
    return ci['main',]['points']
def synthetic(root=D):
    u=json.loads((root/'constructed.json').read_text())
    s=json.loads((root/'expected.json').read_text())
    assert {k for k in u['queries'] if k.startswith('prefix')}=={'prefix'+format(i,'03b') for i in range(8)}
    assert len(u['training'])==8
    flags=s['checks']
    assert flags['digest_refused'] is True
    assert len(flags['inner_folds'])==9 and flags['inner_folds'][-1]==flags['inner_folds'][-2]
    assert set(flags['inner_folds'])==set(range(4))
    for arm in ('reuse','historical','adapter'):assert flags['split_'+arm]==[True]*4
    assert flags['branches']['adapter']['164'][1]==0 and flags['branches']['reuse']['164'][1]>0
    assert set(flags['branches'])=={'reuse','historical','adapter'}
    assert set(flags['branches']['reuse'])==set(flags['branches']['adapter'])
    for path,line_counts in flags['branches'].items():
        assert line_counts
        assert all(int(l)>0 and len(c)==2 and all(isinstance(v,int) and v>=0 for v in c) for l,c in line_counts.items())
    assert len(s['fragile'])==len(u['fragile'])*3
    assert {(v[0],v[1]) for v in s['fragile']}==set(itertools.product(u['fragile'],('reuse','historical','adapter')))
    for case,arm,step,status,indices in s['fragile']:
        assert step in ('lookup','forward') and status
        assert all(0<=i<len(s['values']) for i in indices)
    for w,p,d,ids,z in s['values']:
        assert len(ids)==2 and len(z)==2
        for j,k in itertools.product(range(2),repeat=2):
            if z[j][k]:
                assert w[j][k]==[1,0] and p[j][k]==[0,0]
            else:assert sum(w[j][k])>0
    seq={k:list(v) for k,v in u['queries'].items()}
    blocks=[row[j:j+200] for row in u['training'] for j in range(0,len(row),200)]
    keys=set()
    expected=set()
    for section in ['native','integer','float','held']:
        items={f'block{i}':v for i,v in enumerate(blocks)} if section=='held' else seq
        for k,v in items.items():
            for i in range(min(len(v)+1,200)):expected.add((section,k,i))
    for section,key,i,qa,e,b,x,y,z,dp in s['records']:
        assert (section,key,i) not in keys
        keys.add((section,key,i))
        row=seq[key] if section!='held' else blocks[int(key[5:])]
        v=(row+[0])[i]
        assert v==qa
        exposed=i>=2 and v>0 and row[i-1]>0 and row[i-2]==row[i-1] and (row[i-1]-v)%110==0
        assert exposed==e and (e and row[i-1]==v)==b
        assert all(0<=j<len(s['values']) for j in [x,y,z])
        if qa==0:assert dp is None
        else:
            assert all(abs(v)<=1 for v in dp)
            close(dp[0]+dp[2],dp[1])
    assert keys==expected
    assert {x[1] for x in s['records'] if x[5]} >= {'prefix000','prefix111','upper_bound','long_wrong','long_right'}
    assert any(x[3]==0 for x in s['records'])
    assert any(any(any(t) for t in s['values'][k][4]) for r in s['records'] if r[3]>0 for k in r[6:9])
    return len(keys)
def main():
    if not __debug__:raise SystemExit('Remove the optimize flag')
    manifest={}
    for l in (D/'SHA256SUMS').read_text(encoding='ascii').splitlines():
        h,name=l.split('  ')
        assert Path(name).name==name and name not in manifest
        manifest[name]=h
    assert {p.name for p in D.iterdir() if p.is_file()}==set(manifest)|{'SHA256SUMS'}
    for name,h in manifest.items():
        if hashlib.sha256((D/name).read_bytes()).hexdigest()!=h:raise ValueError('Digest mismatch '+name)
    guide=(D/'RESULTS.md').read_text(encoding='utf8')
    for table in ('archive','subgroups','intervals','probabilities','support','lookup','scorer','conditions'):
        assert manifest[table+'.csv'] in guide
    n=synthetic()
    lineage=doc('lineage.json')
    assert lineage['matched_modules']==21 and lineage['matched_data_files']==3
    assert lineage['branch_line']==164
    for label in ('earlier','public'):
        a,b=[lineage[label+'_'+s]['normalized_function_sha256'] for s in ['wrapper','port']]
        assert (a==b)==lineage[('legacy' if label=='earlier' else 'public')+'_functions_equal']
    observed=doc('expected.json')['records']
    summary=idx('synthetic','section',4)
    for (k,),v in summary.items():
        sample=[x for x in observed if x[0]==k]
        assert int(v['positions'])==len(sample)
        assert int(v['scored'])==sum(x[9] is not None for x in sample)
        assert int(v['exposed'])==sum(x[4] for x in sample)
        assert int(v['fired'])==sum(x[5] for x in sample)
        close(v['max_abs_probability_delta'],max(abs(x[9][2]) for x in sample if x[9] is not None))
        assert int(v['legacy_vs_adapter'])==sum(x[7]!=x[8] for x in sample)
        assert int(v['reuse_vs_adapter'])==sum(x[6]!=x[8] for x in sample)
        assert int(v['probability_different'])==sum(x[9] is not None and x[9][2]!=0 for x in sample)
    head=doc('headline.json')
    assert head['SyntheticTotal']==n and head['SyntheticDifferent']==sum(x[7]!=x[8] for x in observed)
    main=next(x for x in rows('intervals') if x['view']=='main')
    for key,col in [('Low','lower'),('Gap','points'),('High','upper')]:close(head[key],round(float(main[col]),3))
    archive={x['version']:float(x['main']) for x in rows('archive')}
    close(head['Archive'],round(100*(archive['official']-archive['fixed']),3))
    lookup=idx('probabilities','view group contrast',168)
    for arm,col in [('reuse','ReuseDiff'),('adapter','RemovalDiff')]:
        x=lookup['main','any',arm+'_historical-'+arm+'_adapter']
        assert int(x['unequal'])==head[col] and int(x['n'])==head['Positions']
    score_rows=rows('scorer')
    assert head['RouteTotal']==len(score_rows)==6
    assert head['RoutePass']==sum(r['original_assertion']=='PASS' for r in score_rows)
    assert head['WithinPass']==sum(r['filtered_auxiliary_assertion']=='PASS' for r in score_rows)
    assert head['Fold']==head['Seed']==1 and head['Coverage']==95
    gap=census()
    print(f'PASS {len(manifest)} files, {n} constructed positions, main signed AUC gap {float(gap):+.5f} points')
if __name__=='__main__':main()
