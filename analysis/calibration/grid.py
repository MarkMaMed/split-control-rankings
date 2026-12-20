"""Frozen Norman score sensitivity after validation-only scalar calibration."""
from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent; R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import aggregate,ranges
if not __debug__:raise RuntimeError('Enable assertions')
def work(s,g,a):
    assert a.shape==(5,3) and np.all(a>0) and np.isfinite(a).all()
    grid=np.arange(454,910);results={}
    for key,u in [('raw',np.ones_like(a)),('validation',a)]:
        t=np.ones_like(s['sq']);t[:,:3,:]=u[:,:,None]
        sep=g['selfdot']-g['maxdot']/t
        if not (sep>1e-8).all():raise ValueError('insufficient separation')
        z=dict(s)
        for k,power in [('sq',2),('mx',2),('ip',1),('mc',1),('third',1)]:z[k]=s[k]*t**power
        ref=lambda v:v['ip'][:,:4]/np.sqrt(v['sq'][:,:4]*v['sq'][:,4:])
        err=np.max(abs(ref(s)-ref(z)));assert err<1e-12
        mu,w=np.stack([aggregate(z,int(m)) for m in grid],axis=1)
        # A model's lower endpoint must beat each competing upper endpoint.
        margin=(mu-w)[...,None]-(mu+w)[:,:,None,:]-1e-10
        margin[:,:,np.arange(4),np.arange(4)]=np.inf
        assert np.isfinite(mu).all() and np.isfinite(w).all()
        neural=margin[:,:,:3,:3].min(axis=-1)
        lead=neural.max(axis=-1)
        assert np.all((neural>0).sum(-1)<=1)
        top=np.where(lead>0,neural.argmax(-1),-1)
        add=margin[:,:,3,:3].min(axis=-1)
        rows=[]
        for j in range(5):
            lo=margin[:,j,0,1];hi=-margin[:,j,1,0]
            rows.append(dict(fold=j+1,leaders={str(n):ranges(grid,top[:,j]==n) for n in (-1,0,1,2)},
                gap_gears_scgpt=[[float(lo[k]),float(hi[k])] for k in (0,-1)],
                certified_lead={str(d):int(sum(lead[:,j]>d)) for d in (0.,.001,.005,.01,.02)},
                pair_clear={str(d):int(sum((lo>d)|(hi<-d))) for d in (0.,.001,.005,.01,.02)},
                min_additive=float(np.min(add[:,j])),min_winner=float(np.min(lead[:,j]))))
        results[key]=dict(scales=u.tolist(),rows=rows,sep=float(sep.min()),reference_max_error=float(err),
                          resolved=int(sum((lead>0).ravel())),additive=int(sum((add>0).ravel())))
    assert results['raw']['resolved']==2111
    return results
def main():
    a=np.array(json.loads((D/'scalars.json').read_text())['norman'])
    z=work(dict(np.load(R/'moments/sufficient.npz')),dict(np.load(R/'witness/witness.npz')),a)
    (D/'grid.json').write_text(json.dumps(z,indent=2,allow_nan=False))
    for k,v in z.items():
        print(k,'resolved',v['resolved'],'additive',v['additive'],'sep',v['sep'])
        for r in v['rows']:print(r['fold'],r['leaders'],r['certified_lead'],np.round(r['gap_gears_scgpt'],5).tolist())
if __name__=='__main__':main()
