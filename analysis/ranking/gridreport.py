"""Reproduce the extended width-grid classifications. Rebuild deterministic bounds first."""
from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
from replay import endpoints
def ranges(h):
    sets=np.split(np.arange(456),np.flatnonzero(np.diff(h)!=0)+1)
    return [[int(x[0]+454),int(x[-1]+454),int(h[x[0]])] for x in sets]
def count(M):
    y=M[:,:3,:3].copy();y[:,np.arange(3),np.arange(3)]=np.inf
    g=y.min(-1);x=g.argmax(1);x[g.max(1)<=0]=-1
    return dict(runs=ranges(x),unresolved=int((x<0).sum()),decisive=int((g.max(1)>.005).sum()),lead=float(g.max(1).min()),risk=float(np.maximum(0,-g.max(1)).max()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    q=json.loads((D/'wide_grid.json').read_text())
    K=q['family'];assert K==246240
    archive=np.load(D/'wide_grid.npz')
    out=[];final={}
    for row in q['cases']:
        d=row['width'];f=row['fold']-1;cal=row['cal']
        tag=('calwide_' if cal else 'panel_')+str(d)
        full=archive[tag+'_base'][:,f].copy();lo=archive[tag][:,f].copy()
        info=count(full);assert info['runs']==row['base']
        if info['unresolved']:
            assert not cal
            z=np.load(D/f'stream_{d}.npz');idx=z['index']
            assert z['fold']==f+1 and z['error']<1e-10
            a=dict(np.load(D/f'panel_{d}.npz'))
            w=np.stack([aggregate(a,int(i)+454)[1,f,:3] for i in idx])
            low=full[idx,:3,:3]+(w[:,:,None]+w[:,None,:])*endpoints(z['log'],1024,K)
            np.testing.assert_allclose(low,z['lo'],atol=1e-11,rtol=0)
            np.testing.assert_allclose(low[[0,-1]],lo[[0,-1],:3,:3],atol=1e-10,rtol=0)
            lo[idx,:3,:3]=low
        refined=count(lo)
        assert np.all(lo+lo.swapaxes(-1,-2)<0)
        out.append(dict(fold=f+1,width=d,calibrated=cal,conditional=row['conditional'],base=info,updated=refined,
            min_additive=row['lowadd'],gap909=[float(lo[-1,0,1]),float(-lo[-1,1,0])]))
        final[tag+'_'+str(f+1)]=lo
        if refined['unresolved'] or f==0 and cal:print(tag,f+1,refined)
    print('strict',sum(456-r['updated']['unresolved'] for r in out if not r['calibrated']))
    print('min lead calibrated',min(r['base']['lead'] for r in out if r['calibrated']))
    (D/'gridreport.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    np.savez_compressed(D/'gridfinal.npz',**final)
