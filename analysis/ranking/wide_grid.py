from pathlib import Path
import numpy as np,json,sys,math
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
from ablation import log_units
from replay import endpoints
if not __debug__:raise RuntimeError('assertions required')
K=8*456*5*12+2*456*5*6
n=7275;t=499
# Coefficients of (1+x+x^2)^t(1+x)^(n-2t) by its logarithmic derivative.
a=[1]
for k in range(909):
    x=(n-t-2*k)*a[k]+((n+t-2*(k-1))*a[k-1] if k else 0)+((n-k+2)*a[k-2] if k>1 else 0)
    assert x%(k+1)==0
    a.append(x//(k+1))
ms=np.arange(454,910)
prob=np.array([a[m]/math.comb(n,int(m)) for m in ms])
assert max(prob)<3.51e-14 and np.all(np.diff(prob)<0)
results=[];arrays={}
def run(d,cal):
    key='calwide' if cal else 'panel'
    q=dict(np.load(D/f'{key}_{d}.npz'))
    if cal:np.testing.assert_allclose(q['gamma'],q['dotval']/q['sqval'],atol=1e-14)
    nmod=q['sq'].shape[1]-1
    assert nmod==(3 if cal else 4)
    sep=q['separation']
    if d<=1000:
        y=np.load(D/f'sep_{d}.npz')
        sep=np.maximum(sep,y['improved'])
    f=(sep<=1e-8).sum((1,2))
    assert f.tolist()==([0,1,8,0,5] if d==500 else [0]*5)
    pad=1e-10+8*prob[:,None]*f[None,:]
    c,w=np.stack([aggregate(q,int(m)) for m in ms],axis=1)
    wd=w[...,None]+w[...,None,:]
    lo=c[...,None]-c[...,None,:]-wd-pad[:,:,None,None]
    base=lo.copy()
    if not cal:
        for j,b in enumerate([0,455]):
            score,r,v=q['records'][:,j].transpose(3,0,1,2)
            logs=log_units((v[...,None]+v[...,None,:]+(r[...,None]-r[...,None,:]))/wd[b]).sum(1)
            lo[b]+=wd[b]*endpoints(logs,1024,K)
    assert np.max(lo+lo.swapaxes(-1,-2))<0
    arrays[f'{key}_{d}']=lo
    arrays[f'{key}_{d}_base']=base
    for fold in range(5):
        def ranges(z):
            x=z[:,fold,:3,:3].copy()
            x[:,np.arange(3),np.arange(3)]=np.inf
            gap=x.min(-1);h=gap.argmax(-1);h[gap.max(-1)<=0]=-1
            sets=np.split(np.arange(456),np.where(np.diff(h)!=0)[0]+1)
            return [[int(ms[x[0]]),int(ms[x[-1]]),int(h[x[0]])] for x in sets]
        r=dict(width=d,fold=fold+1,cal=cal,base=ranges(base),refined_endpoints=ranges(lo),lowadd=float(base[:,fold,3,:3].min()) if not cal else None,
            small_gap=lo[[0,455],fold,0,1].tolist(),large_gap=(-lo[[0,455],fold,1,0]).tolist(),conditional=bool(f[fold]))
        results.append(r)
        if fold==0 or len(r['base'])>1:print(d,fold+1,cal,r['base'],r['refined_endpoints'])
for d in [500,1000,2000,4000,8000,12000,16000,19264]:run(d,False)
for d in [12000,16000]:run(d,True)
print(K,len(results),min(x['lowadd'] for x in results if not x['cal']))
(D/'wide_grid.json').write_text(json.dumps(dict(family=K,cases=results),allow_nan=False,indent=2))
np.savez_compressed(D/'wide_grid.npz',**arrays)
