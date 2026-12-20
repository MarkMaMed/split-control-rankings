"""Retrospective direct-product ceiling and synchronized three-bank check."""
import json, sys, numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import aggregate
from replay import endpoints,lambdas,bs
if not __debug__:raise RuntimeError('assertions required')
def log_units(u):
    # A zero stays in the product, with log mass -inf on the zero-shift branch.
    if (u<0).any() or not np.isfinite(u).all():raise ValueError('invalid nonnegative observation')
    with np.errstate(divide='ignore'):
        return np.log(u[None]+lambdas.reshape((-1,)+(1,)*u.ndim))
def check_zero():
    for b in [1,8,1024]:
        z=log_units(np.zeros((b,2)))
        assert np.isneginf(z[0]).all() and np.isfinite(z[1:]).all()
        assert not endpoints(z.sum(1),b,30).any()
    try:log_units(np.array([-1.]))
    except ValueError:pass
    else:raise AssertionError
def ceiling():
    out=[]
    for b in bs:
        z=np.load(D/f'checkpoint_{b}.npz')
        L=(z['avg']+2)*np.exp(-np.log(13680/.05)/b)-2
        L[:,:,np.arange(3),np.arange(3)]=np.inf
        x=L.min(-1).max(-1)
        out.append(dict(b=b,total=int((x>0).sum()),large=int((x>.005).sum()),split1=int((x[:,0]>0).sum()),best1=float(x[:,0].max())))
    assert out[-1]['total']==1824 and max(x['split1'] for x in out)==0
    return out
def comparison():
    keys=['Base','ESM','Random']
    z=[np.load(D/f'ext_{k}.npz') for k in keys]
    s=[dict(np.load(R/'moments/external'/f'moments_{k}.npz')) for k in keys]
    for a,f in zip(s,z):
        assert a['N']==11485 and a['sq'].shape==(3,1047) and a['separation'].min()>0
        for key in ['N','K','T','MM','sq','ip','mx','mc','third']:
            assert np.array_equal(a[key] if a[key].ndim==0 else a[key][-1],s[0][key] if a[key].ndim==0 else s[0][key][-1])
        assert np.array_equal(f['m'],z[0]['m'])
    ref=np.array([(a['ip'][0]/np.sqrt(a['sq'][0]*a['sq'][-1])).mean() for a in s])
    rows=[]
    for i,m in enumerate(z[0]['m']):
        sc,r,W=np.stack([f['records'][:,i,0] for f in z],1).transpose(2,0,1)
        assert sc.shape==(1024,3) and (abs(r)<=W+1e-12).all()
        c,w=np.stack([aggregate(a,int(m))[:,0] for a in s]).T
        ctr=c[:,None]-c;wd=w[:,None]+w
        diff=r[:,:,None]-r[:,None,:];wt=W[:,:,None]+W[:,None,:]
        assert wd.min()>0
        logs=log_units((wt+diff)/wd).sum(1)
        low=ctr+wd*(endpoints(logs,len(sc),30)-1)-1e-10
        lo=ctr-wd-1e-10
        p=sc[:1023:3]
        ind=np.stack([sc[k:1023:3,k] for k in range(3)],1)
        assert p.shape==ind.shape==(341,3)
        def count(t):return np.bincount(t.argmax(-1),minlength=3).tolist()
        def lead(x):
            y=x.copy();np.fill_diagonal(y,np.inf)
            return float(y[ref.argmax()].min())
        def std(t):return (t[:,1]-t[:,[0,2]].T).std(axis=1,ddof=1).tolist()
        rows.append(dict(m=int(m),avg=sc.mean(0).tolist(),raw=lo.tolist(),refined=low.tolist(),lead=[lead(lo),lead(low)],paired=count(p),independent=count(ind),std_p=std(p),std_i=std(ind)))
    return dict(models=keys,reference=ref.tolist(),groups=rows)
if __name__=='__main__':
    check_zero()
    out=dict(ceiling=ceiling(),rpe1=comparison())
    print(out['rpe1']['reference'])
    for row in out['rpe1']['groups']:print(*(row[k] for k in ['m','lead','paired','independent','std_p','std_i']))
    (D/'ablation.json').write_text(json.dumps(out,indent=2,allow_nan=False))
