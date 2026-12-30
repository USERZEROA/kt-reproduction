"""Produce unordered summaries from a holder's private replay. No sequential exports."""
import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import check
from archive import load_published,historical

def compress(values,stream,cell):
    keep=np.sort(values[np.isfinite(values)])
    n=len(keep)
    check.require(n>0 and len(values)==check.SIZES[stream],'replicate count')
    bins=Counter((math.floor(float(x)*10000),int(x>0)-int(x<0)) for x in keep)
    rows=[dict(stream=stream,cell=cell,bin=b,sign=s,frequency=v) for (b,s),v in sorted(bins.items())]
    r=dict(stream=stream,cell=cell,invalid=len(values)-n)
    for tag,num in [('lo',1),('hi',39)]:
        a,b,_=check.bracket(n,num)
        for letter,i in [('a',a),('b',b)]:
            name=tag+'_'+letter
            r[name+'_rank']=i
            r[name]=float(keep[i-1])
    return rows,r

def summarize(private,output,history):
    output.mkdir(mode=0o700,exist_ok=False)
    for name in ['support.csv','folds.csv','overlap.csv']:
        shutil.copyfile(private/name,output/name)
    check.write(output/'history.csv',history)
    hist=[];ranks=[]
    truth={}
    for stream,cell in check.KEYS:
        with np.load(private/(cell+'.npz'),allow_pickle=False) as z:
            v=z[stream]
            if stream=='pooled':
                check.require(np.array_equal(v,np.r_[z['streamA'],z['streamB']],equal_nan=True),'pool mismatch')
            rows,r=compress(v,stream,cell)
            hist.extend(rows)
            ranks.append(r)
            finite=v[np.isfinite(v)]
            truth[stream,cell]=(z['observed'].item(),z['folds'],np.percentile(finite,[2.5,97.5]),
                                int((finite<=0).sum()),int((finite>=0).sum()))
    check.write(output/'histogram.csv',hist)
    check.write(output/'ranks.csv',ranks)
    obs,stats,decisions=check.calculate(output)
    for t in stats:
        s=t['cell']
        point,per,ci,left,right=truth[t['stream'],s]
        check.close(point,obs[s]['point'])
        for i,v in enumerate(per):
            check.close(v,obs[s]['fold'+str(i)])
        check.close(t['lower'],ci[0])
        check.close(t['upper'],ci[1])
        check.require((left,right)==(t['le'],t['ge']),'direct sign count')
    check.write(output/'distributions.csv',stats)
    check.write(output/'decisions.csv',decisions)
    check.reconcile(obs,stats,decisions,history)
    return check.verify(output)

if __name__=='__main__':
    import os
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    ref=historical(load_published(args.archive)) if args.archive else check.read(HERE/'history.csv')
    summarize(args.work,args.out,ref)
    for name,fields in [('support',['cell']),('folds',['cell','arm','fold']),('overlap',['left','right']),
                        ('histogram',['stream','cell','bin','sign']),('ranks',['stream','cell']),
                        ('distributions',['stream','cell']),('decisions',['version','cell'])]:
        expected=check.read(HERE/(name+'.csv'))
        obtained=check.read(args.out/(name+'.csv'))
        check.compare(obtained,expected,fields)
    print('All exported replay tables match the distributed tables.')
