"""Compare the published snapshots with the re-summarized bootstrap.
No prediction directory is opened here.
"""
import csv
import hashlib
import json
from pathlib import Path

# Keys are roles, digests refer to the public files in the companion archive.
PUBLIC={
'keen':'c6a62230fddca10633c7b844e2f3615285f5589b3a533ad00da629c580db2104',
'denoise':'d22c5bc9a1435b13ac4cbf7c4429db29819816bc1f4ebd59a45512eb51b411cd',
'initial':'e0c060a27745df3a7328e1a56d37199eb0052645eea3c50dfcffbc2a77c381dc',
'corrected':'102836009424119800a5dcc25183938abb428927220f37a167d1f4083c61c610',
'parallel':'e877036500baadd59187171b6fcab9b119a18077e0e8740c44fc75c9542fefaa'}
LABELS={'增益方向复现':'positive','方向相反':'negative','未区分':'includes_zero',
        '修复后低于 AKT':'negative','修复后仍高于 AKT':'positive',
        '修复后与 AKT 未区分':'includes_zero','未完成':'incomplete'}

def require(ok):
    if not ok:
        raise ValueError('historical record binding failed')

def load_published(root):
    root=Path(root).resolve()
    with (root/'MANIFEST.tsv').open(encoding='utf8',newline='') as f:
        manifest=list(csv.DictReader(f,delimiter='\t'))
    found={}
    for role,digest in PUBLIC.items():
        name,=[r['file'] for r in manifest if r['public_sha256']==digest]
        file=(root/name).resolve(strict=True)
        require(file.is_relative_to(root) and file.suffix=='.json')
        data=file.read_bytes()
        require(hashlib.sha256(data).hexdigest()==digest)
        found[role]=json.loads(data)
    return found

def historical(s):
    data=[]
    def add(key,role,cell,boot,label,adj,pos):
        r=dict(version=key,cell=cell,snapshot=role,label=LABELS[label],adjusted=adj)
        if boot is not None:
            require(boot['folds']==[0,1,2,3,4])
            counts=list(boot['n_models'].values()) if 'n_models' in boot else [boot['n_models_arm1'],boot['n_models_arm2']]
            require(counts and all(n==15 for n in counts))
            r.update(roster=boot['n_learners'],events=pos['common'],
                     lost_conflicts=pos.get('dropped_question_or_label',0),
                     draws=boot['B'],invalid=boot['n_nan_replicates'],point=boot['d'],
                     lower=boot['ci'][0],upper=boot['ci'][1],raw=boot['p'])
            for i,v in enumerate(boot['d_per_fold']):
                r['fold'+str(i)]=v
        else:
            require(r['label']=='incomplete' and adj==1)
        data.append(r)
    for a in ('original','causal'):
        for r in s['keen']['tables']['keen_vs_akt']:
            tag='keen-'+r['dataset']+('-original' if a=='original' else '-repair')
            add('keen','keen',tag,r['boot_'+a+'_minus_akt'],r['verdict_'+a],r['p_holm_'+a],
                dict(common=r['positions_common']))
    tab,=[v for v in s['denoise']['tables'].values() if isinstance(v,list) and v and 'boot_plain' in v[0]]
    for r in tab:
        require(r['published_gain']>=0)
        add('denoise','denoise','denoise-'+r['dataset']+'-'+r['baseline'],
            r['boot_plain'],r['verdict'],r['p_holm'],r['positions'])
    def part(key,prefix):
        t,=[v for k,v in s[key]['tables'].items() if k.startswith(prefix)]
        return t
    first=part('initial','gains (')
    corr=part('corrected','gains_erratum')
    shared=part('corrected','shared-substream')
    parallel=s['parallel']['rows']
    require(len(first)==len(corr)==len(shared)==len(parallel)==5)
    for a,b,c,d in zip(first,corr,parallel,shared):
        require(len({(t['family'],t['dataset']) for t in (a,b,c,d)})==1)
        tag=a['family']+'-'+a['dataset']+'-'+a['family']
        old=a.get('boot')
        require((old is None)==(a['dataset']=='assist2015'))
        require(a['p_holm']==b['first_reading_p_holm'])
        if old:
            require(old==b['boot'] and a['verdict']==b['verdict'])
        pos=(a if old else b)['positions']
        add('ir_initial','initial',tag,old,a['verdict'],a['p_holm'],pos)
        add('ir_corrected','corrected',tag,b['boot'],b['verdict'],b['p_holm_erratum'],pos)
        alt=c.get('boot')
        if alt:
            require(c['p_raw']==alt['p'])
        add('ir_initial_shared','parallel',tag,alt,c.get('label',a['verdict']),c['p_holm_parallel'],pos)
        require(d['p_raw']==(alt or b['boot'])['p'])
        add('ir_corrected_shared','corrected+parallel',tag,alt or b['boot'],
            c.get('label',b['verdict']),d['p_holm_erratum'],pos)
    require(len(data)==33)
    return data
