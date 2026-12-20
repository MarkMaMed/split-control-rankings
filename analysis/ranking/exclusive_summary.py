from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent;R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
from intervals import ranges
from replay import endpoints
if not __debug__:raise RuntimeError('enable assertions')
q=np.load(D/'exclusive.npz')
assert q['err']<1.e-10
lo=q['center']-q['radius']
m=np.arange(454,910)
out={}
for key,x in [('base',lo),('seq',lo+q['radius']*endpoints(q['wealth'],1024,5472))]:
    ans=[]
    for col,i in enumerate([1,3]):
        z=x[:,col]-1e-10
        assert np.max(z+z.swapaxes(1,2))<0
        z[:,np.arange(3),np.arange(3)]=np.inf
        lead=z.min(-1)
        rows=dict(split=i,leader={str(k):ranges(m,v>0) for k,v in enumerate(lead.T)},open=ranges(m,lead.max(1)<=0),
            gap=[[float(z[l,0,1]),float(-z[l,1,0])] for l in [0,-1]])
        if key=='base':
            v=json.loads((D/'overlap.json').read_bytes())['original'][i-1]['pair']['leader']
            for k,t in v.items():
                expected=[[max(a,454),min(b,909)] for a,b in t if max(a,454)<=min(b,909)]
                assert expected==rows['leader'][k]
        ans.append(rows)
    out[key]=ans;print(key,ans)
(D/'exclusive_summary.json').write_text(json.dumps(out,allow_nan=False,indent=2))
