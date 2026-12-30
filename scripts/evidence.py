"""Post hoc reporting from the distributed aggregate records. Python >=3.10, standard library.
No new predictions, calibration, hypothesis tests or registered decisions. Run with --out NEW_DIRECTORY.
Input paths and hashes are bound in supplement/posthoc/inputs.sha256. All AUC gaps are in points
unless named raw. Cases lacking a denominator remain blank. No imports from training or reader code.
"""
from pathlib import Path
import argparse,csv,hashlib,io,json,math,re,statistics
from collections import defaultdict
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
F='frozen_outputs/'
P='supplement/posthoc/'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError("Use an empty output directory")
    approved={}
    for line in (ROOT/P/'inputs.sha256').read_text(encoding='utf8').splitlines():
        h,r=line.split('  ',1)
        if Path(r).is_absolute() or '..' in Path(r).parts or r in approved or sha(ROOT/r)!=h:
            raise ValueError(r)
        approved[r]=h
    def read(r):
        if r not in approved:raise ValueError(r)
        return (ROOT/r).read_text(encoding='utf8')
    def js(r):return json.loads(read(r))
    def tb(g):
        return js(F+(g if '/' in g else 'p2_stats3/'+g)+'/result.json')['tables']
    def rows(r):return list(csv.DictReader(io.StringIO(read(r))))
    def save(n,rs):
        if not rs:raise ValueError(n)
        with (out/n).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
    macros={}
    def m(name,value,src):
        if name in macros or not re.fullmatch('[A-Za-z]+',name):raise ValueError(name)
        path=(out/src if (out/src).is_file() else ROOT/src)
        macros[name]=(str(value),src,sha(path))
    def points(x):return float(x)*100
    def near(x,y):return abs(x-y)<1e-11
    # 1. Absolute comparisons. Use full precision and show three fixed tolerances.
    A=[]
    def absolute(cell,model,ds,metric,pub,mu,sd,primary,source):
        delta=points(mu)-points(pub)
        A.append(dict(cell=cell,model=model,dataset=ds,metric=metric,registered_absolute=int(primary),
            reference=points(pub),mean=points(mu),sd=points(sd),local_minus_source=delta,
            lower=points(mu)-2*points(sd),upper=points(mu)+2*points(sd),in_band=int(abs(delta)<=2*points(sd)),
            within_0p1=int(abs(delta)<=.1),within_0p5=int(abs(delta)<=.5),within_1=int(abs(delta)<=1),
            verified_original_protocol='unresolved',source=source))
    for g in ['g1r','g1p']:
        for x in tb(g)['V_reproduction']:
            absolute(g,'KeenKT',x['dataset'],'KC plain',x['paper'],x['mean_A_original'],x['seed_sd'],True,F+'p2_stats3/'+g+'/result.json')
    fo=tb('g2')['finer_own'];v4=fo['V4_83.23 (addendum 1c 7.4)']
    facts=js(P+'sources.json')
    for name,pub,src in [('V4',v4['paper'],F+'p2_stats3/g2/result.json'),('scale prose',facts['scale_auc']/100,P+'sources.json')]:
        absolute(name,'FINER','assist2009','skill',pub,v4['mean'],v4['seed_sd_official'],name=='V4',src)
    for x in rows('results/denoisekt/absolute.csv'):
        absolute(x['config'],'DenoiseKT',x['dataset'],x['metric'],x['published'],x['mean_auc'],x['seed_sd'],
                 x['config']=='registered' and x['metric']=='window','results/denoisekt/absolute.csv')
    save('absolute.csv',A)
    reg=[x for x in A if x['registered_absolute']]
    targets=set((x['model'],x['dataset'],x['reference']) for x in reg)
    m('AbsoluteCells',len(reg),'absolute.csv');m('AbsoluteTargets',len(targets),'absolute.csv')
    for key,tag in [('0p1','Tenth'),('0p5','Half'),('1','One')]:
        m('Within'+tag,sum(x['within_'+key] for x in reg),'absolute.csv')
    for key,tag in [('lower','Low'),('upper','High'),('mean','Mean')]:
        m('Fin'+tag,format(next(x[key] for x in reg if x['cell']=='V4'),'.4f'),'absolute.csv')
    m('ScaleRef',facts['scale_auc'],P+'sources.json')
    m('FinLimit',facts['finer_lr_max'],P+'sources.json')
    m('MaxWidth',facts['denoise_width_max'],P+'sources.json')
    # 2. Per-seed release transfer and pooled FINER controls.
    D=rows(P+'denoise_runs.csv'); FR=rows(P+'finer_runs.csv')
    byseed=[]
    DS=('assist2009','nips_task34','ednet')
    for ds in DS:
        for slot in ('rel','1','2','all'):
            rs=[x for x in D if x['dataset']==ds and slot in ('all',x['seed_slot'])]
            assert len(rs)==(15 if slot=='all' else 5)
            assert len(set((x['fold'],x['seed_slot']) for x in rs))==len(rs)
            for metric in ('window','plain'):
                a=next(x for x in A if x['cell']=='D' and x['dataset']==ds and x['metric']==metric)
                mu=mean(points(x[metric]) for x in rs)
                if slot=='all':assert near(mu,a['mean'])
                byseed.append(dict(dataset=ds,slot=slot,metric=metric,n=len(rs),mean=mu,source=a['reference'],
                    local_minus_source=mu-a['reference'],widths='|'.join(sorted(set(x['width'] for x in rs))),
                    seeds_by_fold='|'.join(x['seed'] for x in rs),mean_all_slots=a['mean']))
    save('denoise_by_seed.csv',byseed)
    for metric,name in [('plain','Plain'),('window','Window')]:
        for slot,tag in [('all','All'),('rel','Release')]:
            m('D'+tag+name,', '.join(format(x['mean'],'.2f') for x in byseed if x['slot']==slot and x['metric']==metric),'denoise_by_seed.csv')
    m('DWidth',max(int(x['width']) for x in D),P+'denoise_runs.csv')
    dcontrast=[]
    for x in rows('results/denoisekt/arm_mean_differences_posthoc.csv'):
        for metric in ('plain','window'):
            a=next(r for r in A if r['cell']==x['denoisekt_config'] and r['dataset']==x['dataset'] and r['metric']==metric)
            b=next(r for r in rows('results/denoisekt/baseline_bands.csv') if r['dataset']==x['dataset'] and r['metric']==metric and r['baseline']==x['baseline'])
            gap=a['mean']-points(b['mean_auc'])
            assert abs(gap-float(x[metric+'_difference_points']))<.000501
            dcontrast.append(dict(dataset=x['dataset'],config=x['denoisekt_config'],metric=metric,baseline=x['baseline'],
                local=a['mean'],default_baseline=points(b['mean_auc']),difference=gap,paired='no',interval='unavailable'))
    save('denoise_margins.csv',dcontrast)
    for cfg,tag in [('registered','Reg'),('D','Transfer'),('B','Grid')]:
        for met,mname in [('window','Win'),('plain','Std')]:
            vals=[v['difference'] for v in dcontrast if v['config']==cfg and v['metric']==met and v['dataset']=='nips_task34']
            m('Nips'+tag+mname,('%+.2f to %+.2f'%(min(vals),max(vals))).replace('-','$-$'),'denoise_margins.csv')
    fin=[]
    census=fo['exposure_census']
    for v in ('official','fixed','fixed_oof','official_oof'):
        rr=[x for x in FR if x['version']==v]
        assert len(rr)==len(set((x['fold'],x['seed']) for x in rr))==15
        n=sum(int(x['zero_entries']) for x in rr);total=sum(int(x['trend_slots']) for x in rr)
        for key in ('main_rows','all_rows_n','all_positions'):assert len(set(x[key] for x in rr))==1
        for x in rr:
            assert int(x['trend_slots'])==4*sum(census[k]['positions'] for k in ('train_d'+x['fold'],'valid_d'+x['fold'],'test'))
            if x['probe_n']:assert int(x['probe_n'])==census['test']['positions'] and int(x['probe_exposed'])==census['test']['exposed']
        if v in fo['zero_frequency_entries_total']:
            z=fo['zero_frequency_entries_total'][v];assert (n,total)==(z['entries'],z['of_cells'])
        fin.append(dict(version=v,zero_entries=n,trend_slots=total,zero_percent=100*n/total,
            **{k:mean(points(r[k]) for r in rr) for k in ['main','all_rows','no_first']},
            **{k:int(rr[0][k]) for k in ['main_rows','all_rows_n','all_positions']},
            probe_runs=sum(bool(x['probe_n']) for x in rr),main_positions='unrecorded',split_zero_counts='unrecorded'))
    save('finer_summary.csv',fin)
    split=[]
    for k,x in census.items():
        split.append(dict(split=k,positions=x['positions'],exposed=x['exposed'],fired=x['fired'],trend_slots_per_run=4*x['positions'],zero_entries='unrecorded by split'))
    save('finer_census.csv',split)
    for key,tag in [('main','Main'),('all_rows','All'),('no_first','NoFirst')]:
        m('Gap'+tag,format(fin[0][key]-fin[1][key],'.3f'),'finer_summary.csv')
    for idx,tag in [(0,'Orig'),(1,'Fixed')]:
        m('Zero'+tag,format(fin[idx]['zero_entries'],','),'finer_summary.csv')
        m('Rate'+tag,format(fin[idx]['zero_percent'],'.3f'),'finer_summary.csv')
    for key,tag in [('trend_slots','TrendSlots'),('main_rows','MainRows'),('all_rows_n','AllRows'),('all_positions','ProbeN')]:
        m(tag,format(fin[0][key],','),'finer_summary.csv')
    for key,tag in [('exposed','Exposed'),('fired','Fired')]:m('Fin'+tag,format(census['test'][key],','),'finer_census.csv')
    for g,tag in [('g3','First'),('p2_stats_rerun/g3','Replaced')]:
        m('Port'+tag,format(points(tb(g)['g3']['cost_official_oof_minus_fixed_oof']),'.3f'),F+(g if '/' in g else 'p2_stats3/g3')+'/result.json')
    # 3. Prefix audit. Report the continuous maxima and both flags; neither is a causal test.
    a=tb('p2_stats3e/g4e');g4=a['g4'];extra=a['g4e (addendum 1e part 2)']
    model=[]
    keys=('f1_reverse_order_max_dp','f2_flip_other_rows_max_dp','f3_small_batch_max_dp')
    for x in extra['library_models']:
        name=x['model']; ds=x['dataset'];v=g4['library_per_model'][name][ds];ci=x['counts_in']
        maxima={k:v[k] for k in keys}
        assert all(math.isfinite(val) and 0<=val<=1 for val in maxima.values())
        model.append(dict(model=name,dataset=ds,**maxima,
             **{k[:2]+'_ge_1e_minus5':int(u>=1e-5) for k,u in maxima.items()},
             **{k[:2]+'_gt_1e_minus4':int(u>1e-4) for k,u in maxima.items()},
             prefix=v['status'],asset=x['asset_1E-G4-6']['class'],N_nat=int(ci['N_nat']),same_implementation=int(bool(ci['N_nat_same_implementation'])),
             repeat_or_witness='causal replay unavailable'))
    assert len(set((r['model'],r['dataset']) for r in model))==len(model)==64
    save('batch.csv',model)
    for threshold,key in [('ge_1e_minus5','Flag'),('gt_1e_minus4','High')]:
        m('Batch'+key,sum(any(x[k[:2]+'_'+threshold] for k in keys) for x in model),'batch.csv')
    m('BatchPairs',len(model),'batch.csv')
    m('BatchValues',len(model)*len(keys),'batch.csv')
    m('BatchOther',format(max(x[keys[1]] for x in model),'g'),'batch.csv')
    for name,tag,k in [('iekt','IEKT',0),('sparsekt','Sparse',2),('cgmkt','CGM',2),('ukt','UKT',2)]:
        for ds,dtag in [('assist2009','A'),('nips_task34','N')]:
            r=next(x for x in model if x['model']==name and x['dataset']==ds)
            m('Batch'+tag+dtag,format(r[keys[k]],'.6f' if not k else '.8f'),'batch.csv')
    same=[sum(x['same_implementation'] for x in model if x['dataset']==ds) for ds in DS[:2]]
    assert len(set(same))==1
    m('SameNative',same[0],'batch.csv')
    g4source=F+'p2_stats3e/g4e/result.json'
    m('Localized',extra['I1']['scoring_witness_plan104']['complete_scoring_witness_combinations'],g4source)
    m('ControlKinds',len(set(x['control'] for x in extra['I1']['scoring_witness_plan104']['rows'])),g4source)
    prec=[]
    for k,x in g4['g6']['ukt_float64|nips_task34'].items():
        prec.append(dict(condition=k,metric=keys[2],float32=x['float32_g4'][keys[2]],float64=x['float64'][keys[2]],same_maximizer='unknown'))
    save('ukt_precision.csv',prec)
    m('UktPrec',format(max(x['float64'] for x in prec)*1e10,'.2f'),'ukt_precision.csv')
    m('UktConds',len(prec),'ukt_precision.csv')
    # 4. Analyse the already paired estimates. Invert 2 min(p-, p+) only if <1,
    # with reported finite B. A zero-count upper limit is for one simulated tail.
    tails=[];folds=[];support=[];ss=[];omit=[];validation=[]
    def add(group,ds,arm,b,adj,src):
        B=b['B']-b['n_nan_replicates']
        assert 0<=b['p']<1 and B>0
        n=round(B*b['p']/2)
        assert near(b['p'],2*n/B)
        upper=1-.05**(1/B) if n==0 else ''
        tails.append(dict(family=group,dataset=ds,arm=arm,n_learners=b['n_learners'],estimate_points=points(b['d']),
            low_points=points(b['ci'][0]),high_points=points(b['ci'][1]),B=B,smaller_inclusive_tail=n,
            raw_empirical=b['p'],holm_empirical=adj,zero_single_tail_upper95=upper,
            single_tail_mcse_plugin=(math.sqrt((n/B)*(1-n/B)/B) if n else ''),source=src))
        per=b.get('d_per_fold')
        if per:
            assert len(per)==5 and near(mean(per),b['d'])
            for i,d in enumerate(per):
                folds.append(dict(family=group,dataset=ds,arm=arm,fold=b['folds'][i],gap=points(d),
                    leave_this_fold_out=points(mean(per[:i]+per[i+1:])),same_sign_count=sum(t*b['d']>0 for t in per),source=src))
    def coverage(group,ds,arm,d):
        bounds=d.get('per_model_min_max',['',''])
        support.append(dict(family=group,dataset=ds,arm=arm,common=d['common'],pre_alignment_min=bounds[0],pre_alignment_max=bounds[1],
            min_loss=bounds[0]-d['common'] if bounds[0]!='' else '',max_loss=bounds[1]-d['common'] if bounds[1]!='' else '',
            dropped_question_or_label=d.get('dropped_question_or_label','')))
    for x in tb('keen_akt')['keen_vs_akt']:
        for v in ('original','causal'):
            add('Keen-AKT',x['dataset'],v,x['boot_'+v+'_minus_akt'],x['p_holm_'+v],F+'p2_stats3/keen_akt/result.json')
        coverage('Keen-AKT',x['dataset'],'both',dict(common=x['positions_common'],per_model_min_max=x['positions_per_model_min_max']))
    for x in tb('g5')['tabD_gains']:
        add('Denoise',x['dataset'],x['baseline'],x['boot_plain'],x['p_holm'],F+'p2_stats3/g5/result.json')
        coverage('Denoise',x['dataset'],x['baseline'],x['positions'])
    ir=tb('p2_stats3ir/ira_err1')['gains_erratum_version (Holm over five; four from the first reading)']
    first=tb('p2_stats3ir/ira')['gains (decision cells; Holm family = the gains judged here)']
    for x in ir:
        add('IR',x['dataset'],x['family'],x['boot'],x['p_holm_erratum'],F+'p2_stats3ir/ira_err1/result.json')
        y=next(r for r in first if (r['dataset'],r['family'])==(x['dataset'],x['family']))
        coverage('IR',x['dataset'],x['family'],x['positions'] if 'positions' in x else y['positions'])
    for g in ('g1r','g1p','p2_stats3x/g1x'):
        t=tb(g);src=F+(g if '/' in g else 'p2_stats3/'+g)+'/result.json'
        for key,tag in [('AB_reads_future','AB'),('OC_original_minus_causal','OC')]:
            for x in t[key]:add(g.split('/')[-1]+'-'+tag,x['dataset'],tag,x['boot'],x['p_holm'],src)
        for x in t['iso_checks_valid']:
            for key in ('a_le_u','b_at_u','d_le_u','e_le_u'):
                if not isinstance(x.get(key),dict):continue
                r=x[key]
                validation.append(dict(group=g,dataset=x['dataset'],version=x.get('version',''),check=key,
                    runs=r['runs'],measured=r['runs_measured'],triggered=r['runs_read'],max_dp=r['max'],history_responded=x['c_responds_runs']))
    s2=js(F+'p2_stats2/p2_stats2.json')['tables']
    for k,family in [('K1_bootstrap','initial-AB'),('K2_kt16_original_vs_fully_causal','initial-OC'),('K3_p2_05_paper_budget','paper-OC')]:
        for x in s2[k]:add(family,x['dataset'],family.split('-')[-1],x['boot'],x['p_holm'],F+'p2_stats2/p2_stats2.json')
    for fam in set(x['family'] for x in tails):
        famrows=sorted((x for x in tails if x['family']==fam),key=lambda x:x['raw_empirical'])
        adj=0
        for i,x in enumerate(famrows):
            adj=max(adj,min(1,(len(famrows)-i)*x['raw_empirical']))
            assert near(adj,x['holm_empirical']),fam
    save('tails.csv',tails);save('folds.csv',folds);save('support.csv',support);save('validation.csv',validation)
    m('Draws',tails[0]['B'],'tails.csv')
    assert len(set(x['B'] for x in tails))==1
    m('TailLimit',format(1-.05**(1/tails[0]['B']),'.5f'),'tails.csv')
    m('PathRows',len(tails)-18,'tails.csv')
    for v,tag in [('original','Orig'),('causal','Repair')]:
        x=[r for r in folds if r['family']=='Keen-AKT' and r['dataset']=='assist2009' and r['arm']==v]
        m('Fold'+tag,sum(r['gap']<0 for r in x),'folds.csv')
        m('Leave'+tag,('%.2f to %.2f'%(min(r['leave_this_fold_out'] for r in x),max(r['leave_this_fold_out'] for r in x))).replace('-','$-$'),'folds.csv')
    for g in ('ac6','g5r'):
        rr=next(iter(tb('p2_stats_ac/'+g).values()))
        for r in rr:
            arm=r.get('version',r.get('baseline'));combos=r['combinations']
            keys=('keenkt_seed','akt_seed') if g=='ac6' else ('seed_a','seed_b')
            assert len(combos)==9 and len(set((x[keys[0]],x[keys[1]]) for x in combos))==9
            for x in combos:
                ss.append(dict(group=g,dataset=r['dataset'],arm=arm,seed_a=x[keys[0]],seed_b=x[keys[1]],
                    points=points(x['d']),**{'fold'+str(i):points(d) for i,d in enumerate(x['per_fold'])}))
            for key in keys:
                for seed in sorted(set(x[key] for x in combos),key=str):
                    keep=[points(x['d']) for x in combos if x[key]!=seed]
                    omit.append(dict(group=g,dataset=r['dataset'],arm=arm,omit_from=key,seed=seed,remaining_mean=mean(keep)))
    save('single_seed.csv',ss);save('leave_seed.csv',omit)
    x=[r['points'] for r in ss if r['group']=='ac6' and r['dataset']=='assist2009' and r['arm']=='causal_zp']
    m('SingleRange',('%+.2f to %+.2f'%(min(x),max(x))).replace('-','$-$'),'single_seed.csv')
    # 5. Count only the prediction runs entering each contrast, never a tuning trial.
    links=js(F+'p2_stats_rerun/keen_akt/view_manifest.json')['links']
    mapping={x['path']:x['kind'] for x in links};assert len(mapping)==len(links)
    rr=[];sel=tb('g1r')['selection']['selected']
    for ds in ('assist2009','assist2015'):
        for arm in ('original','causal_zp'):
            lr=sel[ds+'|'+arm];ver=arm.split('_')[0]
            for k in range(5):
                for seed in (1,2,42):
                    path=f'p2_results/keenkt_g1r/keenkt16d_{ds}_f{k}_s{seed}_released_inclusive_zp_lr{lr}_{ver}_r1_pred.npz'
                    rr.append(dict(dataset=ds,comparison=arm,model='KeenKT',fold=k,seed=seed,kind=mapping[path]))
                for seed in (1,2,3407):
                    path=f'p2_results/rescore_r2/akt_kc/{ds}_akt_f{k}_s{seed}.npz'
                    rr.append(dict(dataset=ds,comparison=arm,model='AKT',fold=k,seed=seed,kind=mapping[path]))
    save('rerun_coverage.csv',rr)
    def ratio(model):
        ratios=set()
        for ds in ('assist2009','assist2015'):
            for v in ('original','causal_zp'):
                part=[x for x in rr if x['dataset']==ds and x['comparison']==v and model in ('all',x['model'])]
                ratios.add(str(sum(x['kind']=='replaced' for x in part))+'/'+str(len(part)))
        ans,=ratios;return ans
    for key,tag in [('all','Selected'),('AKT','Akt'),('KeenKT','Keen')]:m('Rerun'+tag,ratio(key),'rerun_coverage.csv')
    seed,=set(x['seed'] for x in rr if x['kind']=='not_rerun');m('RetainedSeed',seed,'rerun_coverage.csv')
    # 6. Descriptive single-seed ranking under all three scoring pipelines.
    km=[x for x in rows('results/unit/kcmask.csv') if x['dataset']=='algebra2005']
    ar=[]
    for k in ('kc_all','kc_no_sibling','question_level'):
        for rank,x in enumerate(sorted(km,key=lambda x:-float(x[k])),1):
            ar.append(dict(scoring=k,rank=rank,model=x['model'],score=points(x[k])))
    save('algebra.csv',ar)
    for k,tag in [('kc_all','All'),('question_level','Question'),('kc_no_sibling','First')]:
        d={x['model']:x['score'] for x in ar if x['scoring']==k}
        m('Algebra'+tag,('%+.2f'%(d['akt']-d['sparsekt'])).replace('-','$-$'),'algebra.csv')
    # New manuscript numbers resolve to a file and a full SHA, including context from prior sources.
    manifest='supplement/coverage.tsv'
    cats=read(manifest).splitlines()[1:]
    m('Hashed',len(cats),manifest);m('Generated',sum('\textracted\t' in r for r in cats),manifest)
    for tag,n in [('PrimaryLabels',24),('ExtraLabels',4),('GainFamilies',3)]:
        m(tag,n,'scripts/recompute_verdicts.py')
    for tag,val in facts['source_constants'].items():m(tag,val,P+'sources.json')
    text=['% Post hoc. Unchanged registered labels. Files under supplement/posthoc/derived unless a full relative path is shown.']
    for name,(v,src,h) in macros.items():
        text+=['% '+src+' SHA-256 '+h,r'\newcommand{\Rev'+name+'}{'+v+'}']
    (out/'evidence_macros.tex').write_bytes(('\n'.join(text)+'\n').encode('utf8'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
