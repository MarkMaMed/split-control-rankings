"""Post-freeze R20 diagnostic. Run beside joint_report.json and matched/.
Re-couple fixed score lists with and without collisions of trial indices.
No additional permutations, no new confidence statements or model fits.
"""
from pathlib import Path
import json,math,itertools
import numpy as np
D=Path(__file__).resolve().parent
def count(x):
    n,h=x.shape
    assert 4<=n<=1024 and h in (3,4) and np.isfinite(x).all()
    for a,b in itertools.combinations(x.T,2):
        assert np.intersect1d(a,b).size==0, 'cross-model ties'
    left=[];distinct=[]
    for j,t in enumerate(x.T):
        b=np.delete(x,j,axis=1).T
        def num(tested):
            return np.searchsorted(np.sort(tested),t,side='left').astype(np.int64)
        left.append(int(np.prod([num(v) for v in b],axis=0,dtype=np.int64).sum()))
        def free(*values):
            u=np.maximum.reduce(values)
            return num(u)-(u<t)
        a=[free(v) for v in b]
        z=np.prod(a,axis=0,dtype=np.int64)
        if h==3:z-=free(*b)
        else:
            for i in range(3):z-=a[i]*free(b[(i+1)%3],b[(i+2)%3])
            z+=2*free(*b)
        assert z.min()>=0
        distinct.append(int(z.sum()))
    assert sum(left)==n**h and sum(distinct)==math.perm(n,h)
    return left,distinct
def check():
    for n,h in [(5,3),(5,4),(7,4)]:
        X=np.random.default_rng([2027,n,h]).normal(size=(n,h))
        for q,v in enumerate(count(X)):
            tuples=itertools.permutations(range(n),h) if q else itertools.product(range(n),repeat=h)
            winners=[max(range(h),key=lambda j:X[i[j],j]) for i in tuples]
            assert v==np.bincount(winners,minlength=h).tolist()
def row(v,x,k):
    r=v[k];h=4 if k=='four' else 3
    s=x[:,:h];f=np.array(v['reference'][:h]);w=f.argmax()
    assert w==r['reference'] and s.shape==(1024,h)
    assert (s.argmax(1)!=w).sum()==r['paired']['n']
    out=dict(tag=v['tag'],m=v['m'],roster=k,reference=int(w),expected=r['winner'],
             paired=r['paired']['n']/1024,independent=r['independent']['n']/1024,
             paired_ref_loss=r['paired']['loss'],independent_ref_loss=r['independent']['loss'],direction=r['paired_reduces'])
    for name,tally in zip(('product','distinct'),count(s)):
        pmf=np.array(tally)/sum(tally)
        out[name]=dict(count=tally,denominator=sum(tally),displacement=1-float(pmf[w]),loss=float(pmf@(f.max()-f)))
    return out
def summary(xx):
    out={}
    for t in ['product','distinct']:
        marks=[int(np.sign(r[t]['displacement']-r['paired'])) for r in xx]
        out[t]=dict(lower=marks.count(1),higher=marks.count(-1),equal=marks.count(0),
                matched_direction=sum(b==r['direction']!=0 for b,r in zip(marks,xx)),
                separated=sum(r['direction']!=0 for r in xx),
                signed_loss_tradeoff=sum((r[t]['displacement']-r['paired'])*(r[t]['loss']-r['paired_ref_loss'])<0 for r in xx),
                largest_abs_difference_from_fresh=max(abs(r[t]['displacement']-r['independent']) for r in xx))
    out['largest_collision_effect']=max(abs(r['product']['displacement']-r['distinct']['displacement']) for r in xx)
    return out
if __name__=='__main__':
    check();raw=json.loads((D/'joint_report.json').read_bytes())['rows'];a=[]
    for tag in sorted(set(r['tag'] for r in raw)):
        with np.load(D/'matched'/(tag+'_samples.npz')) as z:paired=z['paired'][:,:,:,0]
        for v in raw:
            if v['tag']==tag:
                i=[2,3,4,8,16].index(v['k'])
                a.extend(row(v,paired[:,i],k) for k in ['three','four'])
    assert len(a)==200
    out=dict(summary={k:summary([x for x in a if x['roster']==k]) for k in ['three','four']},rows=a)
    print(out['summary'])
    outpath=D/'rematch20.json'
    if outpath.exists():
        assert json.loads(outpath.read_bytes())==out
    else:outpath.write_text(json.dumps(out,indent=2,allow_nan=False))
