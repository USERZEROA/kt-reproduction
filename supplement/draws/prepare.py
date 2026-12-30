"""Construct local, confidential manifests from authorized original-layout files."""
import argparse
import csv
import hashlib
import os
from pathlib import Path, PurePosixPath
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from archive import load_published
from inputs import PANELS, KC_MAP, QUESTION_MAPS, kc, need, read_manifest
from replay import write_csv

def source_path(name):
    root,sep,s=name.partition('/')
    need(sep and root=='<ROOT>' and '\\' not in s,'unexpected path')
    # The recorded question-level view pointed to original files with these suffixes.
    s=s.split('/view/')[-1]
    rel=PurePosixPath(s)
    need(not rel.is_absolute() and '..' not in rel.parts and ':' not in s and
         s.endswith(('.npy','.npz','_predictions.txt.gz')),'unexpected input name')
    return s

def fingerprint(root,name):
    p=root/name
    need(p.is_relative_to(root) and p.resolve(strict=True)==p and p.is_file(),'unsafe mapping')
    return dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def prepare(root,archive,output):
    root=root.resolve(strict=True)
    output.mkdir(mode=0o700,exist_ok=False)
    docs=load_published(archive)
    with (HERE/'fit_index.csv').open(newline='',encoding='utf8') as f:
        requests=list(csv.DictReader(f))
    admitted={(role,i):source_path(name) for role in ('keen','denoise','initial','corrected')
              for i,name in enumerate(docs[role]['opened_files']) if name.endswith(('.npy','.npz','.gz'))}
    requested={(r['snapshot'],int(r['file_index'])) for r in requests}
    need(len(requests)==len(requested)==450 and requested==set(admitted),'source inventory')
    rows=[]
    for r in requests:
        path=admitted[r['snapshot'],int(r['file_index'])]
        item={k:r[k] for k in ('dataset','arm','fold','seed','score')}
        rows.append(dict(**item,**fingerprint(root,path)))
    write_csv(output/'fits.csv',rows)
    sources={(ds,k) for panel,ds in PANELS for k in ((KC_MAP,) if kc(panel,ds) else QUESTION_MAPS)}
    maps=[dict(dataset=ds,kind=k,**fingerprint(root,f'pykt-toolkit/data/{ds}/{k}')) for ds,k in sorted(sources)]
    write_csv(output/'maps.csv',maps)
    read_manifest(root,output)

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','archive','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    cfg=parser.parse_args()
    prepare(cfg.root,cfg.archive,cfg.out)
    print('Private inventories validated.')
