"""Decision bounds for a finite uniform pool, using deterministic (float64) moments only."""
from pathlib import Path
from itertools import combinations
import numpy as np,json
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Enable assertions.')
def bounds(s,m):
    raw=np.asarray(s['N'])
    if raw.ndim or raw.dtype.kind not in "iu":raise ValueError("Invalid pool size")
    n=int(raw)
    if isinstance(m,(bool,np.bool_)) or not isinstance(m,(int,np.integer)):raise ValueError("Integer group size required")
    m=int(m)
    if not 0<2*m<=n:raise ValueError("Invalid group size")
    if n<4:raise ValueError("At least four controls required")
    p1,p2,p3,p4=(np.cumprod([(m-k)/(n-k) if m>k else 0 for k in range(4)]))
    rho=(p1-p2)/m**2
    tau=-(p1-3*p2+2*p3)/m**3
    e=rho*s['T'];c=m/(n-m)
    h=((p1-7*p2+12*p3-6*p4)*s['K']+(p2-2*p3+p4)*(s['T']**2+2*s['MM']))/m**4
    vz=h-e*e
    if not np.isfinite(vz).all() or np.any(vz< -1e-12*np.maximum(1.,h)):raise ValueError('Invalid fourth moment')
    vz=np.maximum(vz,0.)
    v=rho*s['mx'];g=tau*s['third']
    U=s['sq']+e
    if not np.all(np.isfinite(U)) or np.min(U)<=0:raise ValueError('Invalid energy')
    delta=(4*v+4*g+vz)/U**2
    if np.min(delta)<-1e-13:raise ValueError('Negative variance')
    delta=np.maximum(delta,0.)
    # Last index on the model axis is the observed bank.
    X=lambda w:w[...,:-1,:]
    Y=lambda w:w[...,-1:,:]
    d=X(s['ip'])-c*e
    common=2*rho*X(s['mc'])-c*vz
    left=common-2*c*X(v)+Y(g)-3*c*X(g)
    right=common-2*c*Y(v)+X(g)-3*c*Y(g)
    val=(d-.5*(left/X(U)+right/Y(U)))/np.sqrt(X(U)*Y(U))
    rad=X(delta)+Y(delta)
    assert np.isfinite(val).all() and np.isfinite(rad).all()
    return val,rad
def aggregate(s,m):
    v,w=bounds(s,m)
    return np.stack([v.mean(-1),w.mean(-1)],axis=0)
def ranges(ms,mask):
    x=np.flatnonzero(mask)
    if not len(x):return []
    return [[int(ms[z[0]]),int(ms[z[-1]])] for z in np.split(x,1+np.flatnonzero(np.diff(x)>1))]
def main():
    s=dict(np.load(D/'sufficient.npz',allow_pickle=False))
    sep=np.load(D/'separation.npy',allow_pickle=False)
    assert s['sq'].shape==sep.shape==(5,5,31) and (sep>1e-8).all() and np.isfinite(sep).all()
    ms=np.arange(454,910)
    mu,w=np.stack([aggregate(s,int(m)) for m in ms],axis=1)
    print('separation',sep.min(),'raw witness misses',int((s['sep']<=0).sum()))
    pad=1e-10
    rows=[]
    for j in range(5):
        summary={}
        for a,b in combinations(range(4),2):
            v=mu[:,j,a]-mu[:,j,b];r=w[:,j,a]+w[:,j,b]+pad
            unresolved=abs(v)<=r
            summary[f'{a}-{b}']=dict(positive=ranges(ms,v>r),negative=ranges(ms,v< -r),unknown=ranges(ms,unresolved),
                count=int(unresolved.sum()),report=[dict(m=int(ms[k]),mid=float(v[k]),radius=float(r[k]),lo=float(v[k]-r[k]),hi=float(v[k]+r[k])) for k in (0,178,188,198,-1)])
        rows.append(summary)
    records={}
    for k in (3,4):
        M=mu[:,:,:k];W=w[:,:,:k]
        # A strict winner beats every other candidate's upper bound.
        eye=np.eye(k,dtype=bool)
        order=(M[...,None]-M[...,None,:]>W[...,None]+W[...,None,:]+pad)|eye
        winner=order.all(axis=-1)
        assert (winner.sum(-1)<=1).all()
        top=winner.sum(-1)>0
        # For the top two in order we first need a resolved winner.
        second=(order.sum(axis=-1)>=k-1)&(~winner)
        two=top&(second.sum(-1)==1)
        label=np.where(top,winner.argmax(-1),-1)
        print(k,'grid',top.size,'winner',int(top.sum()),'top two',int(two.sum()),'endpoints',label[[0,-1]].tolist(),two[[0,-1]].tolist())
        records[k]=dict(winners=int(top.sum()),two=int(two.sum()),n=int(top.size),by_split=[dict(leader={str(a):ranges(ms,label[:,j]==a) for a in range(-1,k)},ambiguous_top_two=ranges(ms,~two[:,j])) for j in range(5)])
    out=dict(m=[454,909],pad=pad,minimum_separation=float(sep.min()),banks=['GEARS','scGPT','scFoundation','additive'],comparison=rows,grid=records)
    print(rows[0]['0-1'])
    print('unresolved',sum(s['count'] for row in rows for s in row.values()),'of',6*5*len(ms))
    (D/'intervals.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
