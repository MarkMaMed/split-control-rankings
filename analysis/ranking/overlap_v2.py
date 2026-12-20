"""Whole finite grid with deterministic removal of overlapping test labels."""
from pathlib import Path
import numpy as np,json,sys,hashlib
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import bounds,ranges
if not __debug__:raise RuntimeError
def load_roster():
    p=D/'roster_hashes.json'
    return np.array(json.loads(p.read_bytes()))
def report(m,v,w,keep):
    u=v[:,:,keep].mean(-1);e=w[:,:,keep].mean(-1)
    lo=(u-e)[:,:,None]-(u+e)[:,None,:]-1e-10
    lo[:,np.arange(4),np.arange(4)]=np.inf
    G=lo[:,:3,:3].min(-1)
    return dict(retained=int(keep.sum()),leader={str(i):ranges(m,x>0) for i,x in enumerate(G.T)},lead_005={str(i):ranges(m,x>.005) for i,x in enumerate(G.T)},
        additive=ranges(m,lo[:,3,:3].min(-1)>0),open=ranges(m,G.max(1)<=0),max_signed_GS=[float(lo[:,0,1].max()),float(lo[:,1,0].max())])
def deletion(m,v,w):
    ans=[]
    for j in [0,1]:
        rivals=[h for h in range(3) if h!=j]
        gap=v[:,j,None]-w[:,j,None]-v[:,rivals]-w[:,rivals]-1e-10
        prefix=np.cumsum(np.sort(gap,axis=-1),axis=-1)/np.arange(1,32)
        lower=prefix.min(1)
        row={}
        for e in [0,.005]:
            n=(lower>e).sum(-1)-1
            best=int(n.max())
            row[str(e)]=dict(max_drop=best,grid=ranges(m,n==best) if best>=0 else [],one_deletion=ranges(m,n>=1),
               checkpoints=[int(n[k-1]) for k in [16,32,64,128,454,909,3637]])
        ans.append(row)
    return ans
def main():
    labs=load_roster();assert labs.shape==(5,31)
    a=np.asarray(json.loads((R/'analysis/calibration/scalars.json').read_text())['norman'])
    g=dict(np.load(R/'witness/witness.npz'));s=dict(np.load(R/'moments/sufficient.npz'))
    m=np.arange(1,int(s['N'])//2+1)
    out={}
    for key,slopes in [('original',np.ones_like(a)),('calibrated',a)]:
        t=np.ones_like(s['sq']);t[:,:3,:]=slopes[:,:,None]
        assert np.all(g['selfdot']-g['maxdot']/t>1e-8)
        z=dict(s)
        for name,e in [('sq',2),('mx',2),('ip',1),('mc',1),('third',1)]:z[name]=s[name]*t**e
        V,W=np.stack([bounds(z,int(k)) for k in m],axis=1)
        rows=[]
        for i,A in enumerate(labs):
            full=np.ones(31,bool);pair=~np.isin(A,labs[2-i]) if i in [0,2] else full
            unique=~np.isin(A,np.delete(labs,i,axis=0))
            v=V[:,i];w=W[:,i]
            rows.append(dict(split=i+1,full=report(m,v,w,full),pair=report(m,v,w,pair),unique=report(m,v,w,unique),deletion=deletion(m,v,w)))
            if i in (0,2):print(key,i+1,[(a,rows[-1][a]['retained'],rows[-1][a]['leader']) for a in ('full','pair','unique')])
        out[key]=rows
    (D/'overlap.json').write_text(json.dumps(out,allow_nan=False,indent=2))
if __name__=='__main__':main()
