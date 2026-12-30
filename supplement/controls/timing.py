"""Data-free counterexamples for a frozen lookup and an excluded maximum."""
from fractions import Fraction as F
from itertools import product

T=F(1,10**6)
def summarize(ds,mask):
    valid=[d for d in ds if d is not None]
    selected=[d for d,v in zip(ds,mask,strict=True) if v and d is not None]
    def counts(v):
        return dict(n=len(v),cross=sum(x>=T for x in v),
                    maximum=float(max(v)) if v else None)
    return dict(tensor=counts(valid),scored=counts(selected))

def run():
    cases={}
    # A single changed value, first hidden and then selected. Index zero is absent.
    for k,d,m in [('excluded_only',[F(1,5),F(0)],[False,True]),
                  ('selected_tie',[T,T],[False,True]),
                  ('larger_excluded',[2*T,T],[False,True]),
                  ('below',[T-F(1,10**9),F(0)],[True,True]),
                  ('no_scored_slot',[T,T],[False,False]),
                  ('silent_history',[F(0),F(0)],[True,True])]:
        cases[k]=summarize(d,m)
    # Three visits to one artificial item. Reuse depends on the response now under edit.
    def feature(x):
        return int(x[0]==x[1]==x[2])
    def read(x,cached_bit):
        return F(1+x[0]+x[1]+cached_bit,5)
    for mode in ['cached','rebuilt','disabled']:
        ds=[]
        scores=[]
        for first,current,selected in product((0,1),repeat=3):
            base=[first,first,current]
            edit=[first,first,1-current]
            feature0=feature(base) if mode!='disabled' else 0
            feature1=feature(edit) if mode=='rebuilt' else feature0
            ds.append(abs(read(base,feature0)-read(edit,feature1)))
            scores.append(bool(selected))
        cases[mode]=summarize(ds,scores)
    checks=[cases['excluded_only']['tensor']['cross']==1,cases['excluded_only']['scored']['cross']==0,
            cases['selected_tie']['scored']['cross']==cases['larger_excluded']['scored']['cross']==1,
            cases['below']['scored']['cross']==0,cases['no_scored_slot']['scored']['maximum'] is None,
            cases['silent_history']['scored']['cross']==0,cases['cached']['scored']['cross']==0,
            cases['rebuilt']['scored']['cross']==4,cases['disabled']['scored']['cross']==0]
    if not all(checks):
        raise ValueError('counterexample mismatch')
    return cases
if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2,sort_keys=True))
