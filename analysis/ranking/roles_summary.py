from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
from ablation import log_units
from replay import endpoints
if not __debug__:raise RuntimeError('Enable assertions')
def main():
    out=[];seen=[]
    for kind in [0,1]:
        for i in range(8):
            x=dict(np.load(D/f'role_{kind}_{i}.npz'))
            y=np.load(D.parent/'split_anchor'/f'd{kind}_{i}.npz')
            np.testing.assert_allclose(x['ref'],y['ref'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(x['lam'],y['lam'],atol=1e-12,rtol=0)
            assert x['N']==y['sizes'][1] and x['error']<1e-10 and x['checks']==180
            assert np.all(x['separation']>1e-8)
            seen.append([float(x['error']),float(x['separation'].min())])
            for j,m in enumerate([454,909]):
                c,w=aggregate(x,m)
                C=c[...,None]-c[...,None,:];W=w[...,None]+w[...,None,:]
                f,r,v=x['records'][:,j].transpose(4,0,1,2,3)
                assert f.shape==(1024,2,5,3) and (abs(r)<=v+1e-12).all()
                z=(v[...,None]+v[...,None,:]+(r[...,None]-r[...,None,:]))/W
                h=log_units(z).sum(1)
                ell=C-W-1e-10
                lo=ell+W*endpoints(h,len(f),16*2*5*2*6)
                assert np.all(ell<=lo) and np.all(lo+lo.swapaxes(-1,-2)<0)
                def row(M):
                    a=M.copy();np.fill_diagonal(a,np.inf)
                    val=a.min(1)
                    return dict(winner=int(val.argmax()) if val.max()>0 else -1,margin=float(val.max()),GS=[float(M[0,1]),float(-M[1,0])],lower=M.tolist())
                for k in [0,1]:
                    for g in range(5):
                        out.append(dict(kind=kind,rotation=i,m=m,fold=g+1,cal=k,ref=int(x['ref'][k,g].argmax()),scores=f[:,k,g].mean(0).tolist(),moment=row(ell[k,g]),refined=row(lo[k,g])))
    assert len(out)==320
    out.sort(key=lambda r:(r['cal'],r['fold'],r['kind'],r['rotation'],r['m']))
    summary={}
    for tag in ['moment','refined']:
        summary[tag]=[]
        for cal in [0,1]:
            s=[r for r in out if r['cal']==cal]
            pairs=np.array([r[tag]['winner'] for r in s]).reshape(5,16,2)
            tt=dict(resolved=int((pairs>=0).sum()),open_pairs=int(np.any(pairs<0,axis=-1).sum()),switches=((pairs[:,:,0]!=pairs[:,:,1]) & (pairs.min(-1)>=0)).sum(1).tolist(),gs_ranges=[])
            for m in [454,909]:
                z=np.array([r[tag]['GS'] for r in s if r['m']==m and r['fold']==1])
                tt['gs_ranges'].append([float(z[:,0].min()),float(z[:,1].max())])
            print(tag,cal,tt)
            summary[tag].append(tt)
    info=dict(max_error=max(x[0] for x in seen),min_sep=min(x[1] for x in seen))
    print(info)
    (D/'roles_summary.json').write_text(json.dumps(dict(info=info,summary=summary,rows=out),indent=2,allow_nan=False))
if __name__=='__main__':main()
