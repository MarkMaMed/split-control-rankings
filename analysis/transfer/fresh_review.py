"""Conditional fresh-stream comparisons. No use of pilot scores in inference."""
from pathlib import Path
import sys,numpy as np,json,itertools
from scipy.stats import beta
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
if not __debug__:raise RuntimeError('enable assertions')
T=16384
def low(s,a,m):
    c,w=aggregate(s,m)
    L=c[:,None]-c;W=w[:,None]+w
    assert W.min()>0 and a.shape==(T,4,3)
    _,r,u=a.transpose(2,0,1)
    z=(u[:,:,None]+u[:,None,:]+r[:,:,None]-r[:,None,:])/W
    assert (z>=0).all()
    gains=[np.zeros_like(W)]
    with np.errstate(divide='ignore'):
        for v in [0.,.125,.5,2.,8.,32.]:
            g=np.log(z+v).sum(0)
            gains.append(np.exp((g-np.log(36*6/.025))/T)-v)
    A=L+W*(np.maximum.reduce(gains)-1)-1e-10
    np.fill_diagonal(A,0.)
    assert (A+A.T).max()<=0
    return A
def counts(x):
    assert x.shape==(T,4) and np.isfinite(x).all()
    assert np.all((x==x.max(1)[:,None]).sum(1)==1)
    n=np.bincount(x.argmax(1),minlength=4)
    e=.025/(24*2)
    lo=np.array([0. if k==0 else beta.ppf(e,k,T-k+1) for k in n])
    hi=np.array([1. if k==T else beta.isf(e,k+1,T-k) for k in n])
    assert lo.sum()<=1<=hi.sum()
    return n,np.vstack([np.maximum(lo,1-hi.sum()+hi),np.minimum(hi,1-lo.sum()+lo)])
def extreme(q,c):
    # minimize and maximize linear cost over box intersected with simplex
    ends=[]
    for order in [np.argsort(c),np.argsort(-c)]:
        p=q[0].copy()
        for j in order:p[j]+=max(0.,min(q[1,j]-p[j],1-p.sum()))
        assert abs(p.sum()-1)<1.e-11
        ends.append(float(p@c))
    return np.array(ends)
def diff(q,p,c):
    return extreme(q,c)-extreme(p,c)[::-1]
def case(tag,s,k,x,y):
    m=int(s['N'])//k
    L=low(s,x,m)
    A=L.copy();np.fill_diagonal(A,np.inf)
    margins=A.min(1)
    lead=int(margins.argmax()) if margins.max()>0 else None
    f=(s['ip'][:-1]/np.sqrt(s['sq'][:-1]*s['sq'][-1:])).mean(1)
    assert len(np.unique(f))==4
    b=int(f.argmax());cost=f[b]-f
    npair,p=counts(x[:,:,0]);nind,q=counts(y)
    # Difference of split regrets cancels the unknown maximum.
    # For any comparator j, take all vertices of the simultaneous gap box.
    by_anchor=[]
    for j in range(4):
        vertices=np.array(list(itertools.product(*zip(L[j],-L[:,j]))))
        val=np.array([diff(q,p,v) for v in vertices])
        by_anchor.append([val[:,0].min(),val[:,1].max()])
    delta=[max(v[0] for v in by_anchor)-1e-12,min(v[1] for v in by_anchor)+1e-12]
    assert delta[0]<=delta[1]
    def miss(j):
        if j is None:return None
        c=np.ones(4);c[j]=0.
        return diff(q,p,c).tolist()
    rec=dict(tag=tag,m=m,k=k,ref=b,lead=lead,lower=L.tolist(),source=f.tolist(),
             paired=npair.tolist(),independent=nind.tolist(),p=p.tolist(),q=q.tolist(),
             reference_miss_difference=miss(b),expected_miss_difference=miss(lead),
             reference_cost=[float(npair@cost/T),float(nind@cost/T)],
             reference_loss_difference=diff(q,p,cost).tolist(),split_loss_difference=delta,
             by_anchor=by_anchor)
    if lead is not None:
        rec['split_loss']=[[float(extreme(a,L[lead])[0]),float(extreme(a,-L[:,lead])[1])] for a in (p,q)]
    return rec
if __name__=='__main__':
    results=[]
    for tag,ks in [('jurkat_0',[16,8]),('k562_3',[16])]:
        with np.load(D/('fresh_'+tag+'.npz')) as z:
            assert z['ks'].tolist()==ks and z['error']<1e-10
            paired=z['paired'];ind=z['independent']
        with np.load(D/'matched'/(tag+'.npz')) as z:s=dict(z)
        for i,k in enumerate(ks):
            r=case(tag,s,k,paired[:,i],ind[:,i])
            print(tag,k,r['lead'],r['paired'],r['independent'],r['reference_loss_difference'],r['split_loss_difference'])
            results.append(r)
    out=D/'fresh_results.json'
    if out.exists():
        saved=json.loads(out.read_bytes())
        for a,b in zip(saved,results,strict=True):
            assert set(a)==set(b)
            for k in a:
                if k=='tag' or a[k] is None or b[k] is None:assert a[k]==b[k]
                else:np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)
    else:out.write_text(json.dumps(results,allow_nan=False,indent=2))
