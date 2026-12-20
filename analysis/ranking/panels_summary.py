from pathlib import Path
import sys,numpy as np,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
from ablation import log_units
from replay import endpoints
widths=[500,1000,2000,4000,8000,12000,16000,19264]
def main():
    rows=[]
    for d in widths:
        a=dict(np.load(D/f'panel_{d}.npz'))
        assert a['N']==7275 and a['checks']==120 and a['error']<1e-11
        if d<=1000:
            with np.load(D/f'sep_{d}.npz') as z:
                assert np.array_equal(z['original'],a['separation'])
                a['separation']=np.maximum(z['improved'],a['separation'])
        ok=a['separation'].min(axis=(1,2))>1e-8
        for k,m in enumerate(a['sizes']):
            c,w=aggregate(a,int(m));wd=w[:,:,None]+w[:,None,:];center=c[:,:,None]-c[:,None,:]
            sc,r,env=a['records'][:,k].transpose(3,0,1,2)
            assert (abs(r)<=env+1e-13).all() and np.isfinite(sc).all()
            x=env[:,:,:,None]+env[:,:,None,:]+(r[:,:,:,None]-r[:,:,None,:])
            g=log_units(x/wd).sum(axis=1)
            lo=center-wd-1e-10
            low=lo+wd*endpoints(g,len(sc),8*5*2*12)
            assert (lo<=low).all() and (low+low.swapaxes(-1,-2)<=0).all()
            def leader(A,z):
                t=A[:z,:z].copy();np.fill_diagonal(t,10.)
                score=t.min(1)
                return int(score.argmax()) if score.max()>0 else -1
            for f in range(5):
                parts=[]
                for L in (lo[f],low[f]):
                    parts.append(dict(gap=[float(L[0,1]),float(-L[1,0])],winner3=leader(L,3),winner4=leader(L,4),lower=L.tolist()))
                rows.append(dict(width=d,fold=f+1,m=int(m),witness=float(a['separation'][f].min()),valid=bool(ok[f]),estimate=sc[:,f].mean(0).tolist(),moment=parts[0],refined=parts[1]))
    for d in widths:
        a=[r for r in rows if r['fold']==1 and r['width']==d]
        print(d,[[r['valid'],r['moment']['winner3'],r['refined']['winner3'],np.round(r['refined']['gap'],6).tolist()] for r in a])
    for tag in ['moment','refined']:
        print(tag,'valid',sum(x['valid'] for x in rows),'neural resolved',sum(x['valid'] and x[tag]['winner3']>=0 for x in rows),'additive',sum(x['valid'] and x[tag]['winner4']==3 for x in rows))
    print('including bounded extension',sum(x['refined']['winner3']>=0 for x in rows),sum(x['refined']['winner4']==3 for x in rows))
    assert len(rows)==80
    (D/'panels_summary.json').write_text(json.dumps(rows,allow_nan=False,indent=2))
if __name__=='__main__':main()
