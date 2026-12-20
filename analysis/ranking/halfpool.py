from pathlib import Path
import numpy as np,sys,json
R=Path(__file__).resolve().parents[2]
D=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'moments'))
from intervals import aggregate,ranges
if not __debug__:raise RuntimeError
g=dict(np.load(R/'witness/witness.npz'));s=dict(np.load(R/'moments/sufficient.npz'))
n=int(s['N']);assert n==7275
a=np.asarray(json.loads((R/'analysis/calibration/scalars.json').read_text())['norman'])
grid=np.arange(1,n//2+1)
out={};cache={}
def summary(m,L):
    L=L.copy()
    assert np.all(np.isfinite(L))
    assert np.max(L+L.swapaxes(-1,-2))<1.e-10
    L[:,:,np.arange(4),np.arange(4)]=np.inf
    gaps=L[:,:,:3,:3].min(-1)
    w=gaps.max(-1)
    k=np.where(w>0,gaps.argmax(-1),-1)
    r=np.maximum(0,-w)
    add=L[:,:,3,:3].min(-1)
    return dict(count=int(w.size),known=int((w>0).sum()),leaders=[{str(j):ranges(m,v==j) for j in [-1,0,1,2]} for v in k.T],
        worst_policy=float(r.max()),add_wins=int((add>0).sum()),min_add=float(add.min()),min_lead=[float(z) for z in w.min(0)],
        min_vs_F=float(L[:,0,:2,2].min()))
for name,slopes in [('original',np.ones_like(a)),('calibrated',a)]:
    t=np.ones_like(s['sq']);t[:,:3,:]=slopes[:,:,None]
    assert (g['selfdot']-g['maxdot']/t>1e-8).all()
    z=dict(s)
    for f,e in [('sq',2),('mx',2),('ip',1),('mc',1),('third',1)]:z[f]=s[f]*t**e
    c,w=np.stack([aggregate(z,int(m)) for m in grid],axis=1)
    L=(c-w)[...,None]-(c+w)[:,:,None,:]-1e-10
    cache[name]=L.copy()
    data={}
    for tag,cond in [('small',grid<454),('main',(grid>=454)&(grid<=909)),('extension',grid>=910),('all',grid>=454)]:
        data[tag]=summary(grid[cond],L[cond])
    data['standard']=[dict(m=n//k,G_minus_S=[float(L[n//k-1,0,0,1]),float(-L[n//k-1,0,1,0])]) for k in [16,8,4,3,2]]
    print(name,data['extension'],data['standard'][-1],flush=True)
    if name=='original':
        assert data['main']['known']==2111
        C=np.load(D/'checkpoint_1024.npz')
        np.testing.assert_allclose((C['center']-C['radius']-1e-10),L[453:909,:,:3,:3],rtol=0,atol=1e-11)
        L[453:909,:,:3,:3]=C['lower']-1e-10
        data['combined']=summary(grid[453:],L[453:])
        G=L[453:,0,0,1];S=L[453:,0,1,0]
        if data['combined']['min_vs_F']>0 and min(G.max(),S.max())>0:
            risk=lambda x,y:float(x*y/(x+y))
            data['optimal_fixed_random']=[risk(G.max(),S.max()),risk((-S).max(),(-G).max())]
            data['optimal_fixed_single']=[float(min(G.max(),S.max())),float(min((-G).max(),(-S).max()))]
            data['adversarial_budgets']=[int(G.argmax()+454),int(S.argmax()+454)]
    out[name]=data
(D/'halfpool.json').write_text(json.dumps(out,indent=2,allow_nan=False))
np.savez_compressed(D/'halfpool.npz',**cache)
