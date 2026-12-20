"""Recompute interval endpoints from stored sufficient statistics. No raw files required."""
from pathlib import Path
import sys,numpy as np,json,math
from scipy.stats import norm
D=Path(__file__).resolve().parent;R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import aggregate
if not __debug__:raise RuntimeError('enable assertions')
read=lambda path:json.loads(path.read_text())
alpha=.05
lambdas=np.array([0.,.125,.5,2.,8.,32.])
bs=[8,16,32,64,128,256,512,1024]
keys=['k562','rpe1','jurkat','hepg2','pt_k562','pt_rpe1','pt_jurkat','pt_hepg2','Base','ESM','Random']
def endpoints(g,b,count):
    t=(g-math.log(count*len(lambdas)/alpha))/b
    # g is a sum of logs of X+lambda, shift is on axis 0
    h=t.copy();h[0]=np.exp(t[0])
    for j,s in enumerate(lambdas[1:],1):h[j]=s*np.expm1(t[j]-np.log(s))
    return np.maximum(h.max(0),0)
def classifications(low):
    lo=low.copy()
    for i in range(3):lo[:,:,i,i]=1e6
    lo=lo.min(-1).max(-1)-1e-10
    return [[int((a>eps).sum()) for eps in (0,.005)] for a in [lo,lo[:,0]]]
def runs(mask):
    ids=np.where(mask)[0]+454
    return [[int(t[0]),int(t[-1])] for t in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(t)]
def norman():
    meta=read(D/'meta.json');out=[]
    assert meta['direct']==360 and meta['direct_error']<1e-10
    s=dict(np.load(R/'moments/sufficient.npz'))
    u,v=np.stack([aggregate(s,m) for m in range(454,910)],axis=1)[:,:,:,:3]
    c=u[...,None]-u[...,None,:];w=v[...,None]+v[...,None,:]
    assert classifications(c-w)==meta['bound']
    for j,b in enumerate([0]+bs):
        if not b:
            lo=c-w;diag={'b':0,'refined':meta['bound']}
        else:
            z=np.load(D/f'checkpoint_{b}.npz')
            np.testing.assert_allclose(c,z['center'],atol=1e-11,rtol=0)
            np.testing.assert_allclose(w,z['radius'],atol=1e-11,rtol=0)
            lo=c+w*(endpoints(z['wealth'],b,456*5*6)-1)
            np.testing.assert_allclose(lo,z['lower'],atol=1e-11,rtol=0)
            diag=meta['checkpoints'][j-1]
            L=456*5*3*len(bs);k=norm.isf(alpha/(2*L));p=np.log(4*L/alpha)
            assert diag['b']==b and diag['refined']==classifications(lo)
            assert np.max(lo+lo.swapaxes(-1,-2))<1.e-10 and np.all(lo>=c-w-1e-10)
            assert diag['normal']==classifications(z['avg']-k*np.sqrt(z['var']/b))
            assert diag['residual_normal']==classifications(c+z['rmean']-k*np.sqrt(z['rvar']/b))
            assert diag['bernstein']==classifications(z['avg']-np.sqrt(2*p*z['var']/b)-28*p/(3*(b-1)))
        l=lo[:,0,0,1]-1e-10;h=-lo[:,0,1,0]+1e-10
        assert np.all(l<=h)
        out.append(dict(**diag,gears=runs(l>0),scgpt=runs(h<0),open=runs((l<=0)&(h>=0)),equivalent=runs((l>-.005)&(h<.005)),width=float(np.mean(h-l)),gap642=[l[188],h[188]],intervals=np.stack([l,h],1).tolist()))
    return out
def external():
    old=read(R/'moments/external/results.json')['results']
    out=[]
    for k in keys:
        z=np.load(D/f'ext_{k}.npz');s=dict(np.load(R/'moments/external'/f'moments_{k}.npz'))
        assert z['checks']==120 and z['max_error']<1e-10
        for i,m in enumerate(z['m']):
            bank=z['records'][:,i];score,r,W=bank.transpose(2,0,1)
            assert score.shape==(1024,2) and np.isfinite(bank).all() and np.all(abs(r)<=W+1e-11)
            u,v=aggregate(s,int(m));c=float(u[0]-u[1]);w=float(v.sum())
            assert abs(c-w-1e-10-old[k][i]['lo'])<1e-10
            eta=(W.sum(1)[:,None]+(r[:,0]-r[:,1])[:,None]*np.array([1.,-1.]))/w
            assert np.min(eta)>0
            logs=np.cumsum(np.log(eta[None]+lambdas[:,None,None]),axis=1)
            track=[]
            for b in [0]+bs:
                l,h=[-1.,-1.] if not b else endpoints(logs[:,b-1],b,110)-1
                a=c+w*l-1e-10;z0=c-w*h+1e-10
                assert a<=z0
                track.append([float(a),float(z0)])
            out.append(dict(key=k,m=int(m),k=(2,3,4,8,16)[i],sample=float(np.mean(score[:,0]-score[:,1])),intervals=track))
    for i,b in enumerate([0]+bs):
        print(b,[[sum((t['intervals'][i][0]>0 or t['intervals'][i][1]<0) for t in g) for g in [out[:20],out[20:40],out[40:]]]])
    for t in out:
        if t['intervals'][0][0]<=0<=t['intervals'][0][1]:
            print(t['key'],t['m'],t['sample'],t['intervals'][-1])
    return out
if __name__=='__main__':
    a=norman();b=external()
    with (D/'summary.json').open('w') as f:json.dump(dict(norman=a,external=b),f,indent=2,allow_nan=False)
