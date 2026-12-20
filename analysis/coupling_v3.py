"""Finite score banks. No randomization or new models required."""
from pathlib import Path
import itertools, json
import numpy as np

D=Path(__file__).resolve().parent
R=D.parent
if not __debug__: raise RuntimeError("Enable assertions")
MARGINS=(0.,.005,.01)
def read(p):return json.loads(p.read_text())

def bounds(x,j,d):
    """Extrema over all permutations of the challengers. Strict exceedance."""
    if x.ndim!=2 or min(x.shape)<1 or x.shape[1]<2 or not 0<=j<x.shape[1] or not np.isfinite(x).all() or not np.isfinite(d) or d<0:
        raise ValueError('require finite nonempty score columns and a nonnegative margin')
    n=len(x)
    t=np.sort(x[:,j])+d
    c=[]
    # The nearest entry on each side suffices by monotonicity.
    a=np.sort(x[:,j])
    for k,v in enumerate(x.T):
        if k==j:continue
        z=np.sort(v);q=np.searchsorted(z,t,side='right')
        for near in (np.maximum(q-1,0),np.minimum(q,n-1)):
            if np.any((z[near]>t)!=((z[near]-a)>d)):
                raise ArithmeticError('ambiguous floating point margin')
        c.append(q)
    c=np.array(c)
    lo=max(0,int((np.arange(1,n+1)-c.min(0)).max()))
    hi=min(n,int((np.arange(n)+(n-c).sum(0)).min()))
    pr=1-float(np.prod(c/n,axis=0).mean())
    assert 0<=lo<=hi<=n and lo/n-1e-12<=pr<=hi/n+1e-12
    return lo,hi,pr

def probability(x,j):
    if x.ndim!=2 or not isinstance(j,(int,np.integer)) or not 0<=j<x.shape[1] or x.shape[1]<2 or not x.shape[0] or not np.isfinite(x).all():
        raise ValueError('expected a valid model index and finite scores')
    # Count strict wins, rejecting even one tie across columns in the product.
    n=len(x)
    p=np.ones(n)
    for k,v in enumerate(x.T):
        if k!=j:
            z=np.sort(v);a=np.searchsorted(z,x[:,j])
            if np.any(a!=np.searchsorted(z,x[:,j],side='right')):
                raise ValueError('cross-column tie, report separately')
            p*=a/n
    return float(p.mean())

def actual(x,f,j):
    n=len(x);idx=x.argmax(1)
    if np.any((x==x.max(1,keepdims=True)).sum(1)>1): raise ValueError('tied winner')
    loss=f.max()-f[idx]
    others=np.delete(x,j,axis=1).max(1)
    counts=[int(np.sum(others>x[:,j]+d)) for d in MARGINS]
    if any(np.any((others>x[:,j]+d)!=((others-x[:,j])>d)) for d in MARGINS):
        raise ArithmeticError('ambiguous observed margin')
    width=[]
    for a in counts:
        z=1.95996398454;p=a/n;h=z*np.sqrt(p*(1-p)/n+z**2/(4*n*n))
        width.append([max(0,(p+z*z/(2*n)-h)/(1+z*z/n)),min(1,(p+z*z/(2*n)+h)/(1+z*z/n))])
    assert counts[0]==np.sum(idx!=j)
    return dict(count=counts,wilson=width,loss=float(loss.mean()),wins=np.bincount(idx,minlength=len(f)).tolist())

def audit(x,ref,names,ind=None,**tags):
    f=np.array(ref,dtype=float);n=len(x);j=int(f.argmax())
    assert x.shape==(n,len(names)) and f.shape==(len(names),) and n>1 and len(names)>1
    assert np.isfinite(f).all() and np.isfinite(x).all() and np.sum(f==f.max())==1
    win=np.array([probability(x,k) for k in range(len(f))])
    assert abs(win.sum()-1)<1.e-12
    paired=actual(x,f,j)
    b=[bounds(x,j,d) for d in MARGINS]
    assert all(a<=l<=h for (a,h,_),l in zip(b,paired['count']))
    assert abs(b[0][2]-(1-win[j]))<1.e-12
    # Compare the smallest score of the empirical mean winner with all rivals' maxima.
    top=int(x.mean(0).argmax())
    gap=float(x[:,top].min()-np.delete(x,top,axis=1).max())
    out=dict(mean_leader=names[top],separation=gap,**tags,n=n,names=names,ref=f.tolist(),leader=names[j],paired=paired,
        means=x.mean(0).tolist(),product=dict(win=win.tolist(),rate=[p for a,h,p in b],
        loss=float(win@(f.max()-f))),range_count=[[a,h] for a,h,p in b])
    if ind is not None:
        assert ind.shape==x.shape and np.isfinite(ind).all()
        out['fresh']=actual(ind,f,j)
    return out

def series(z,r,names,N,**kw):
    assert z.shape==(2,len(names),2,5,5000)
    for k,v in enumerate((2,3,4,8,16)):
        a=z[:,:,:,k]
        for style,s in [('one',a[:,:,0]),('both',a.mean(axis=2))]:
            yield audit(s[0].T,r,names,s[1].T,m=N//v,roles=style,**kw)
