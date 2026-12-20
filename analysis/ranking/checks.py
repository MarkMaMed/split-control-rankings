"""Offline checks of rank regret, numerical cases and time-uniform inversion."""
import numpy as np,json,itertools,sys,math
from pathlib import Path
D=Path(__file__).resolve().parent; R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import bounds
if not __debug__:raise RuntimeError('assertions required')
def exact_toy():
    rng=np.random.default_rng(818)
    pools=0; pairs=0;err=[];allm=[]
    for n in [4,5,6,7,8]:
        Z=rng.normal(size=(n,5))
        Z-=Z.mean(0)
        H=rng.normal(size=(3,1,5))
        v=H@Z.T
        dot=lambda x,y:(x*y).sum(-1)
        z=dot(Z,Z)
        s=dict(N=n,K=z@z,T=z.sum(),MM=((Z@Z.T)**2).sum(),sq=dot(H,H),ip=dot(H,H[-1:]),mx=dot(v,v),mc=dot(v,v[-1:]),third=H@(Z.T@z))
        for m in range(1,n//2+1):
            rows=[]
            for p in itertools.combinations(range(n),m):
                for q in itertools.combinations(sorted(set(range(n))-set(p)),m):
                    u=H[:2,0]-Z[list(p)].mean(0);y=H[2,0]-Z[list(q)].mean(0)
                    rows.append([dot(u,u),np.repeat(y@y,2),u@y])
            e=np.array(rows);s1,s2,J=e.transpose(1,0,2)
            a=s1/s1.mean(0);b=s2/s2.mean(0);F=J/np.sqrt(s1*s2)
            Q=J/np.sqrt(s1.mean(0)*s2.mean(0))*(2-(a+b)/2)
            W=(a-1)**2+(b-1)**2
            assert np.all(abs(F-Q)<=W+1e-12)
            c,w=bounds(s,m)
            err.extend(np.abs(c[:,0]-Q.mean(0)));err.extend(np.abs(w[:,0]-W.mean(0)))
            assert np.all(abs(c[:,0]-F.mean(0))<=w[:,0]+1e-12)
            X=(W.sum(1)+(F-Q)[:,0]-(F-Q)[:,1])/w.sum()
            assert min(X)>=0
            assert abs(c[0,0]-c[1,0]+w.sum()*(X.mean()-1)-np.diff(F.mean(0))[0]*(-1))<1e-11
            pairs+=len(e);pools+=1
    assert max(err)<1.e-11
    return dict(pool_sizes=pools,ordered_pairs=pairs,absolute_max=float(max(err)))
def path_test():
    # All binary paths of length 15. Count optional stopping crossings once per path.
    fail=0;L=[0.,.125,.5,2.,8.,32.];n=15
    for s in itertools.product((0.,2.),repeat=n):
        hit=False
        for shift in L:
            prod=np.cumprod((np.array(s)+shift)/(1+shift))
            if max(prod)>=6/.05-1e-12:hit=True;break
        fail+=hit
    assert fail/(2**n)<=.05
    return dict(paths=2**n,hit=fail)
def decisions():
    j=json.loads((D/'summary.json').read_text())
    out=[]
    for r in j['norman']:
        b=r['b'];a=np.load(D/f'checkpoint_{max(8,b)}.npz')
        lo=(a['lower'] if b else a['center']-a['radius'])-1e-10
        lo[:,:,np.arange(3),np.arange(3)]=0
        max_regret=-lo.min(-1)
        assert np.all(max_regret.min(-1)<.005)
        z=max_regret[:,0,:]<.005
        assert not z[:,2].any()
        regions=[]
        for k in (0,1):
            h=np.where(z[:,k])[0]+454
            assert (np.diff(h)==1).all()
            regions.append([int(h[0]),int(h[-1])])
        out.append(dict(b=b,tolerance=float(max_regret.min(-1).max()),eligible=regions,near_ties=int((z[:,0]&z[:,1]).sum())))
    return out
if __name__=='__main__':
    q=dict(exact=exact_toy(),paths=path_test(),regret=decisions())
    print(q)
    (D/'checks.json').write_text(json.dumps(q,indent=2,allow_nan=False))
