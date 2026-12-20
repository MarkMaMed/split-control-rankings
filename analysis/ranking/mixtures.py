"""Post-R15 same-input comparisons. Offline, only stored arrays. One method at a time."""
from pathlib import Path
import json, numpy as np, math
from scipy.special import logsumexp
if not __debug__:raise RuntimeError('assertions required')
D=Path(__file__).resolve().parent;R=D.parents[1]
import sys
sys.path.insert(0,str(R/'moments'))
from intervals import aggregate
from replay import bs,keys,lambdas
names=['maximum','average','arcsine']
m=513
b=.5+.5*np.cos(np.pi*(np.arange(m)+.5)/m)
def check():
    # independent polynomial expansion / arcsine moments
    from fractions import Fraction
    for k in [1,2,8,11,1024,1025]:
        target=float(Fraction(math.comb(2*k,k),4**k))
        assert abs((b**k).mean()-target)<1e-13
    for seq in [[0,1,2],[0]*8,[.5,3.1,2.,.01,3.5,4.2,.87,0]]:
        p=np.array([1.])
        for x in seq:p=np.convolve(p,[1,x-1])
        truth=sum(x*math.comb(2*i,i)/4**i for i,x in enumerate(p))
        val=np.mean(np.prod(1-b+np.array(seq)[:,None]*b,0))
        assert abs(val-truth)<1e-11
def compare(obs,c,w,K,h):
    # obs [1024, cases, 2]. Deterministic lower floor and upper endpoint.
    assert obs.shape==(1024,len(c),2) and np.isfinite(obs).all() and obs.min()>=0
    assert np.array_equal(c[:,0],-c[:,1]) and (w>0).all()
    w=np.broadcast_to(w,c.shape)
    u=(h+1e-10-c+w)/w
    threshold=np.log(K/.05)
    fixed=u<0
    results=np.broadcast_to(fixed,(3,len(bs)+1,*u.shape)).copy()
    zeros=u==0
    if zeros.any():
        for j,t in enumerate(bs,1):results[:,j]|=zeros&(obs[:t].max(0)>0)
    z=obs.reshape(1024,-1)
    ids=np.where(((u>0)&(u<2)).ravel())[0]
    smallest=1.e20
    for start in range(0,len(ids),8):
        ind=ids[start:start+8]
        Z=z[:,ind];U=u.ravel()[ind]
        with np.errstate(divide='ignore'):
            base=np.cumsum(np.log(Z[:,:,None]+lambdas),0)[np.array(bs)-1]
        l=base-np.array(bs)[:,None,None]*np.log(U[:,None]+lambdas)
        maxlog=l.max(-1)-np.log(len(lambdas))
        mixlog=logsumexp(l,axis=-1)-np.log(len(lambdas))
        assert (mixlog>=maxlog-1e-12).all()
        A=1-b+b*(Z/U)[:,:,None]
        np.log(A,out=A)
        np.cumsum(A,axis=0,out=A)
        avlog=logsumexp(A[np.array(bs)-1],axis=-1)-np.log(len(b))
        levels=np.stack([maxlog,mixlog,avlog])
        smallest=min(smallest,float(abs(levels-threshold).min()))
        results.reshape(3,len(bs)+1,-1)[:,1:,ind]=levels>threshold
    won=results.any(-1)
    if h>=0:assert not results.all(-1).any()
    assert (won[0]<=won[1]).all()
    records={}
    for i,name in enumerate(names):
        G=won[i]
        grid=np.array([0]+bs)
        t=np.where(G.any(0),grid[G.argmax(0)],-1)
        hist={str(k):int((t==k).sum()) for k in [0]+bs+[-1]}
        records[name]=dict(terminal=G.sum(1).tolist(),first=hist,capped_trials=int(np.where(t<0,1024,t).sum()),cleared_by=int(t.max()) if (t>=0).all() else None)
    return records,smallest,results
def main():
    check()
    rec=np.load(D/'mix_observations.npz')
    assert rec['err']<1.e-8
    Z=rec['units']
    for t in bs:
        x=np.load(D/f'checkpoint_{t}.npz')
        c=x['center'];w=x['radius']
        np.testing.assert_allclose(np.log(Z[:t,None]+lambdas[:,None,None]).sum(0),x['wealth'][:,:,0][:,:,[0,1],[1,0]],atol=1e-8,rtol=0)
    target=c[:,0,[0,1],[1,0]];rad=w[:,0,[0,1],[1,0]]
    lower=c-w-1e-10
    lower[:,:,np.arange(3),np.arange(3)]=np.inf
    assert np.all(lower[:,1:].min(-1).max(-1)>.005) and np.all(lower[:,0,:2,2]>.005)
    result={'looks':[0]+bs,'norman_split_1':{},'external':{},'fixed_other_splits':1824}
    signs={}
    distance=[]
    for h in [0.,.005,-.001]:
        r,d,res=compare(Z,target,rad,13680,h)
        distance.append(d)
        for i,t in enumerate(bs,1):
            xp=np.load(D/f'checkpoint_{t}.npz')['lower'][:,0]
            assert np.array_equal(res[0,i],xp[:,[0,1],[1,0]]>h+1e-10)
        print(h,[r[n]['terminal'] for n in names],flush=True)
        result['norman_split_1'][str(h)]=r;signs[str(h)]=res
    arr=[];centers=[];widths=[]
    for key in keys:
        z=np.load(D/f'ext_{key}.npz')
        s=dict(np.load(R/'moments/external'/f'moments_{key}.npz'))
        for i,n in enumerate(z['m']):
            f,rr,weight=z['records'][:,i].transpose(2,0,1)
            a,y=aggregate(s,int(n));cc=a[0]-a[1];ww=y.sum()
            arr.append((weight.sum(1)[:,None]+(rr[:,0]-rr[:,1])[:,None]*np.array([1.,-1.]))/ww)
            centers.append([cc,-cc]);widths.append([ww,ww])
    r,d,res=compare(np.stack(arr,axis=1),np.array(centers),np.array(widths),110,0.)
    distance.append(d);result['external']=r;signs['external']=res
    assert r['maximum']['terminal'][0]==42 and r['maximum']['terminal'][-1]==55
    print('external',[r[n]['terminal'] for n in names],flush=True)
    result['min_log_distance']=min(distance)
    assert min(distance)>1e-8
    print('stopping',result['norman_split_1']['-0.001'])
    (D/'mixtures.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    np.savez_compressed(D/'mixture_flags.npz',**signs)
if __name__=='__main__':main()
