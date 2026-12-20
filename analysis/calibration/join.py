"""Assemble only release-verified positive validation coefficients."""
from pathlib import Path
import numpy as np,json
D=Path(__file__).resolve().parent
def one(key,folds,rows,order):
    a=json.loads((D/'validation'/(key+'.json')).read_text())
    values=[]
    assert len(a['folds'])==folds
    for j,b in enumerate(sorted(a['folds'],key=lambda s:s['fold'])):
        assert int(b['fold'])==j+1
        def scale(name):
            x=b['models'][name]
            assert x['status']=='ok_positive' and x['validation_rows']==rows
            v=x['coefficient']
            assert np.isfinite(v) and v>0 and abs(v-x['numerator']/x['denominator'])<1e-10
            return v
        values.append([scale(k) for k in order])
    return values
names=['gears','scgpt']
a={'norman':one('norman',5,31,names+['scfoundation']),'adamson':one('adamson',2,6,names)}
print(a)
(D/'scalars.json').write_text(json.dumps(a,indent=2,allow_nan=False))
