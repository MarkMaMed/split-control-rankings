"""Finite-horizon upper bounds on the expected count of correct strict signs."""
from pathlib import Path
import json,math,numpy as np
from decimal import Decimal,localcontext
D=Path(__file__).resolve().parent
def run():
    r=json.loads((D/'summary.json').read_text())['norman'][0]
    bands=np.asarray(r['intervals'])
    assert bands.shape==(456,2)
    s=np.maximum(np.abs(bands[:,0]),np.abs(bands[:,1]))
    c=np.load(D/'checkpoint_1024.npz')
    lo=(c['center']-c['radius'])[:,0]-1e-10
    assert np.allclose(lo[:,0,1],bands[:,0],rtol=0,atol=1e-12)
    assert np.allclose(-lo[:,1,0],bands[:,1],rtol=0,atol=1e-12)
    assert np.all(lo[:,:2,2]>.158)
    sign=(bands[:,0]>0)|(bands[:,1]<0)
    assert np.sum(sign)==287
    stats=[]
    for K in (13680,912):
        # Decimal evaluation on endpoints rounded OUTWARD to 8 decimal places.
        with localcontext() as ctx:
            ctx.prec=60
            t=[min(Decimal(1),Decimal(1)/20/K*(1+Decimal(math.ceil(x*1e8))/200000000)**1024) for x in s]
            u=np.minimum(1,.05/K*np.exp(1024*np.log1p(s/2)))
            assert np.max(u-np.array(t,float))<1.e-12
            stats.append(dict(K=K,maximum=float(max(t)),total=float(sum(t)),sum_raw=float(sum(u)),sum_open=float(sum(y for i,y in enumerate(t) if not sign[i]))))
    print(stats)
    (D/'power.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
if __name__=='__main__':run()
