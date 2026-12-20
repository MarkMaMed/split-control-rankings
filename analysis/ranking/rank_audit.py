"""Apply the finite-pool decision audit to a small, aligned array of fixed forecasts.
Reference implementation for clarity. No training, external services or implicit ordering.
"""
from pathlib import Path
import sys,json,argparse,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'moments'))
from intervals import aggregate
from ablation import log_units,lambdas
def center(x):return x-x.mean(-1,keepdims=True)
def dot(x,y):return np.einsum('...p,...p->...',x,y)
def update(z,t,penalty):
    q=(z-penalty)/t
    a=np.exp(q[0])
    for j,l in enumerate(lambdas[1:],1):
        a=np.maximum(a,l*np.expm1(q[j]-np.log(l)))
    return np.maximum(a,0)
def audit(P,Y,C,sizes,draws=0,seed=42,alpha=.05,epsilon=.005):
    P,Y,C=(np.asarray(a,dtype=np.float64) for a in (P,Y,C))
    if C.ndim!=2 or Y.ndim!=2 or P.ndim!=3 or P.shape[1:]!=Y.shape or C.shape[1]!=Y.shape[1] or len(C)<4 or len(P)<2 or not Y.size:
        raise ValueError('need C[N,d], Y[n,d], P[J,n,d], N>=4 and J>=2')
    if not all(np.isfinite(a).all() for a in [P,Y,C]):raise ValueError('nonfinite data')
    n,d=C.shape;h=len(P)
    if (not sizes or len(set(sizes))!=len(sizes) or any(type(m)!=int or m<1 or 2*m>n for m in sizes)
        or type(draws)!=int or draws<0 or not 0<alpha<1 or not 0<=epsilon<=2):raise ValueError('invalid sizes, draws, alpha or tolerance')
    r=C.mean(0);Z=center(C-r);X=center(np.concatenate([P,Y[None]])-r)
    s=dot(X,X);T=dot(Z,Z);v=X@Z.T
    if (s<=0).any():raise ValueError('zero full-reference length')
    # A sufficient witness using the top-m mean, and a ridge residual if needed.
    def cert(a):return np.partition(a,-min(sizes),axis=-1)[...,-min(sizes):].mean(-1)
    failed=s-cert(v)<=1e-9*s
    G=Z@Z.T
    if failed.any():
        u=X[failed];w=u-np.linalg.solve(G+1e-5*T.mean()*np.eye(n),v[failed].T).T@Z
        if np.any(dot(w,u)-cert(w@Z.T)<=1e-9*np.sqrt(dot(w,w)*dot(u,u))):
            raise ValueError('nonzero lengths not proved by this witness')
    stats=dict(N=n,T=T.sum(),K=T@T,MM=(G*G).sum(),sq=s,ip=dot(X,X[-1:]),mx=dot(v,v),
               mc=dot(v,v[-1:]),third=X@(Z.T@T))
    penalty=np.log(len(sizes)*h*(h-1)*len(lambdas)/alpha)
    def decision(l):
        pad=l-1e-10
        np.fill_diagonal(pad,0)
        loss=-pad.min(1);gap=pad.copy();np.fill_diagonal(gap,np.inf)
        return dict(lower=pad.tolist(),max_deficit=loss.tolist(),selected=int(loss.argmin()),
                    eligible=np.flatnonzero(loss<=epsilon).tolist(),leaders=np.flatnonzero(gap.min(1)>0).tolist())
    out=[]
    for m in sizes:
        c0,w0=aggregate(stats,m);c=c0[:,None]-c0;w=w0[:,None]+w0
        if not np.isfinite(c+w).all() or np.any(w<0):raise ValueError('bad moments')
        row=dict(m=m,deterministic=decision(c-w))
        if draws:
            E=s+T.sum()*(n-m)/(m*n*(n-1))
            def parts(a,b):
                U=X[:-1]-a;V=X[-1:]-b
                q=dot(U,U);r2=dot(V,V)
                if (q<=0).any() or (r2<=0).any():raise ValueError('undefined row')
                aa=q/E[:-1];bb=r2/E[-1:]
                t=np.sqrt(aa*bb)
                F=dot(U,V)/np.sqrt(q*r2)
                g=(1-t)**2+.5*t*(np.sqrt(aa)-np.sqrt(bb))**2
                env=(aa-1)**2+(bb-1)**2
                return np.stack([(F*g).mean(-1),env.mean(-1)])
            rng=np.random.default_rng(seed)
            logs=np.zeros((len(lambdas),h,h))
            for i in range(draws):
                idx=rng.permutation(n)
                a=Z[idx[:m]].mean(0);b=Z[idx[-m:]].mean(0)
                residual,envelope=.5*(parts(a,b)+parts(b,a))
                U=envelope[:,None]+envelope+residual[:,None]-residual
                if np.any(abs(U[w==0])>1e-12):raise ArithmeticError('zero-radius inconsistency')
                z=np.divide(U,w,out=np.zeros_like(w),where=w>0)
                logs+=log_units(z)
            row['refined']=decision(c+w*(update(logs,draws,penalty)-1))
        out.append(row)
    return dict(indices='0-based, in supplied order',alpha=alpha,draws=draws,seed=seed,epsilon=epsilon,rows=out)
def test():
    from itertools import combinations
    rng=np.random.default_rng(280)
    Y=rng.normal(size=(5,7));P=np.stack([Y+0.12*rng.normal(size=Y.shape),-Y,Y*.3])
    C=.03*rng.normal(size=(6,7))
    a=audit(P,Y,C,[1,2,3],32)
    for row in a['rows']:
        m=row['m'];scores=[]
        for x in combinations(range(6),m):
            for y in combinations(sorted(set(range(6))-set(x)),m):
                A=center(P-C[list(x)].mean(0));B=center(Y-C[list(y)].mean(0))
                scores.append((dot(A,B)/np.sqrt(dot(A,A)*dot(B,B))).mean(-1))
        true=np.mean(scores,axis=0);lo=np.array(row['deterministic']['lower'])
        assert np.all(true[:,None]-true>=lo-1e-12)
        assert np.all(np.array(row['refined']['lower'])>=lo-1e-12)
    q=audit(P,Y,C*0,[2],10)['rows'][0]
    assert q['deterministic']==q['refined']
    try:audit(P*0,Y,C*0,[2])
    except ValueError:pass
    else:raise AssertionError('singular target')
    print('exact enumeration and zero-variance tests passed')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('input',nargs='?');a.add_argument('--sizes',type=int,nargs='+')
    a.add_argument('--draws',type=int,default=0);a.add_argument('--seed',type=int,default=42)
    a.add_argument('--alpha',type=float,default=.05);a.add_argument('--epsilon',type=float,default=.005)
    v=a.parse_args()
    if v.input is None:test()
    else:
        with np.load(v.input,allow_pickle=False) as data:
            print(json.dumps(audit(data['P'],data['Y'],data['C'],v.sizes,v.draws,v.seed,v.alpha,v.epsilon),allow_nan=False,indent=2))
