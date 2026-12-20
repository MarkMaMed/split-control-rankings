"""Recompute displacement, loss, and a simultaneous binomial family from new draws."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.stats import beta
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from coupling_v3 import audit
if not __debug__:raise RuntimeError('enable assertions')
def work():
    z=np.load(D/'new_draws.npz'); ref=z['reference']; names=z['names'].tolist()
    y=z['scores']
    assert y.shape==(3,2000,2,2,2,5,3) and np.isfinite(y).all() and float(z['max_error'])<1e-10
    def cp(x):
        n=2000;p=.05/(2*160)
        return [0 if x==0 else float(beta.ppf(p,x,n-x+1)),1 if x==n else float(beta.isf(p,x+1,n-x))]
    out=[]
    for j,m in enumerate((454,909)):
        for c,b in enumerate(('raw','validation')):
            for f in range(5):
                h=y[:,:,j,:,c,f]
                for role,w in [('one',h[:,:,0]),('both',h.mean(axis=2))]:
                    own=np.stack([w[i,:,i] for i in range(3)],axis=1)
                    s=audit(w[0],ref[f],names,own,fold=f+1,m=m,bank=b,roles=role)
                    for t in ('paired','fresh'):
                        s[t]['simultaneous']=[cp(x) for x in s[t]['count'][:2]]
                    out.append(s)
                    if not f:
                        print(m,b,role,s['leader'],s['paired']['count'],s['fresh']['count'],np.round(s['product']['rate'],6),s['paired']['loss'],s['fresh']['loss'])
    assert len(out)==40
    (D/'new_results.json').write_text(json.dumps(dict(checks=int(z['checks']),max_error=float(z['max_error']),rows=out),indent=2,allow_nan=False))
if __name__=='__main__':work()
