"""Review check for feature widths, including explicitly conditional sensitivity cases."""
from pathlib import Path
import numpy as np,json,math
D=Path(__file__).resolve().parent
from rare import probability
if not __debug__:raise RuntimeError('assertions required')
a=json.loads((D/'panels_summary.json').read_text())
p=json.loads((D/'rare.json').read_text())
assert p['pairs']==499 and p['minor_mod_1000003']==53315
q=np.load(D/'sep_500.npz')
counts=(np.maximum(q['original'],q['improved'])<=1e-8).sum((1,2))
assert counts.tolist()==p['unresolved']
rows=[]
for x in a:
    m=x['m']
    if not x['valid']:
        assert x['width']==500 and x['fold'] in [2,3,5]
        e=2*int(counts[x['fold']-1])*probability(7275,m,499)
        assert 4*e<2.25e-12
    else:e=0.
    b=dict(width=x['width'],m=m,fold=x['fold'],scope='positive lengths' if x['valid'] else 'conditional on all lengths positive',undefined_upper=e)
    for tag in ['moment','refined']:
        z=np.asarray(x[tag]['lower'])-4*e
        np.fill_diagonal(z,np.inf)
        c=z[:3,:3].min(axis=1)
        info=dict(leader3=int(c.argmax()) if c.max()>0 else -1,lead3=float(c.max()),additive=float(z[3,:3].min()),gap_GS=[float(z[0,1]),float(-z[1,0])])
        assert info['leader3']==x[tag]['winner3'] and info['additive']>.1605
        b[tag]=info
    rows.append(b)
a=sorted(rows,key=lambda r:(r['fold'],r['width'],r['m']))
assert sum(r['scope']=='positive lengths' for r in rows)==74
assert [(r['fold'],r['width'],r['m']) for r in a if r['moment']['leader3']==-1]==[(1,12000,909),(3,500,454)]
assert all(r['refined']['leader3']>=0 for r in rows)
changes=[]
for left,right in zip(a[::2],a[1::2]):
    assert left['fold']==right['fold'] and left['width']==right['width'] and left['m']==454 and right['m']==909
    if left['refined']['leader3']!=right['refined']['leader3']:changes.append([left['fold'],left['width']])
assert changes==[[1,12000],[1,16000],[1,19264]]
print('changes',changes,'certified positive',74,'conditional',6)
print('min expanded',min(r['moment']['additive'] for r in rows))
(D/'conditional.json').write_text(json.dumps(a,allow_nan=False,indent=2))
