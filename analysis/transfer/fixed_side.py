"""One random side only. Inputs are saved contractions, not cell matrices."""
import numpy as np,itertools,json
from pathlib import Path
D=Path(__file__).resolve().parent
def single(s,a,m):
    n=int(s['N']);p1,p2,p3,p4=np.cumprod([(m-i)/(n-i) if m>i else 0 for i in range(4)])
    rho=(p1-p2)/m**2
    tau=(p1-3*p2+2*p3)/m**3
    e=rho*s['T']
    h=((p1-7*p2+12*p3-6*p4)*s['K']+(p2-2*p3+p4)*(s['T']**2+2*s['MM']))/m**4
    U=s['sq'][-1]+e
    var=(4*rho*s['mx'][-1]-4*tau*s['third'][-1]+h-e**2)/U**2
    assert var.min()>-1e-13 and U.min()>0
    val=(a['gy']-(2*rho*a['gm']-tau*a['gt'])/(2*U))/np.sqrt(U)
    c=val.mean(-1)
    w=(a['distance']*np.maximum(var,0)).mean(-1)
    return c[:,None]-c-w-1.e-10,val,var
def validate():
    rng=np.random.default_rng(6271)
    for n in (5,8,11):
        z=rng.normal(size=(n,6));z-=z.mean(0);M=z.T@z;t=z.T@(z*z).sum(1)
        y=rng.normal(size=(3,6))
        g=rng.normal(size=(4,3,6));g/=np.linalg.norm(g,axis=-1,keepdims=True)
        s=dict(N=n,K=((z*z).sum(1)**2).sum(),MM=(M*M).sum(),T=np.trace(M),sq=(y*y).sum(1)[None],mx=(y*(y@M)).sum(1)[None],third=(y@t)[None])
        a=dict(gy=(g*y).sum(2),gm=(g*(y@M)).sum(2),gt=g@t,distance=np.linalg.norm(g[:,None]-g[None,:],axis=-1))
        for m in range(1,n//2+1):
            l,v,b=single(s,a,m)
            zz=np.array([z[list(q)].mean(0) for q in itertools.combinations(range(n),m)])
            x=y[None]-zz[:,None]
            sq=(x*x).sum(-1);u=sq.mean(0);ratio=sq/u
            prod=np.einsum('mnd,knd->mkn',x,g)
            real=(prod/np.sqrt(sq[:,None])).mean((0,2))
            approx=((prod/np.sqrt(u))*(3-ratio[:,None])/2).mean(0)
            np.testing.assert_allclose(approx,v,rtol=0,atol=2.e-14)
            np.testing.assert_allclose(ratio.var(0),b,rtol=0,atol=2.e-14)
            assert (real[:,None]-real[None]>=l).all()
if __name__=='__main__':
    validate()
    rows=[]
    raw=json.loads((D/'joint_report.json').read_bytes())['rows']
    for r in raw:
        tag=r['tag'];m=r['m']
        with np.load(D/'matched'/(tag+'.npz')) as data:s=dict(data)
        with np.load(D/'fixedside'/(tag+'.npz')) as data:a=dict(data)
        assert a['norm']>0
        l,_,_=single(s,a,m)
        tmp=l.copy();np.fill_diagonal(tmp,np.inf)
        gap=tmp.min(1)
        j=int(gap.argmax()) if gap.max()>0 else None
        rows.append(dict(tag=tag,m=m,leader=j,lead=float(gap.max()),original=r['four']['winner'],lower=l.tolist()))
    print('fixed leaders',[(j,sum(r['leader']==j for r in rows)) for j in [0,1,2,3,None]])
    for r in rows:
        if r['tag']=='jurkat_0' or r['leader']!=r['original']:
            print(r['tag'],r['m'],r['leader'],r['original'],round(r['lead'],7),round(r['lower'][0][2],7),round(-r['lower'][2][0],7))
    path=D/'fixed_results.json'
    if path.exists():
        for a,b in zip(json.loads(path.read_bytes()),rows,strict=True):
            for k in ['tag','m','leader','original']:assert a[k]==b[k]
            np.testing.assert_allclose(a['lower'],b['lower'],rtol=1e-10,atol=1e-10)
    else:path.write_text(json.dumps(rows,indent=2,allow_nan=False))
