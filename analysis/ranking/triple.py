"""Three-way winner displacement on existing matched and independently drawn trials."""
from pathlib import Path
import numpy as np,json
from scipy.stats import beta
D=Path(__file__).resolve().parent;R=D.parents[1]
if not __debug__:raise RuntimeError('assertions required')
def compare():
    ref=np.array(json.loads((D/'ablation.json').read_text())['rpe1']['reference'])
    assert np.argmax(ref)==1
    q=[np.load(R/f'paired_scores/{file}.npz')['s'][:,0].mean(1) for file in ['paired','independent']]
    a=.05/20
    def row(t):
        assert t.shape==(3,5000) and np.isfinite(t).all() and np.min(np.diff(np.sort(t,axis=0),axis=0))>1e-12
        wi=t.argmax(0);s=int((wi!=1).sum())
        ci=[0 if not s else beta.ppf(a,s,5001-s),1 if s==5000 else beta.ppf(1-a,s+1,5000-s)]
        return dict(wins=np.bincount(wi,minlength=3).tolist(),changes=s,ci=ci,loss=float((ref.max()-ref[wi]).mean()))
    def product(t):
        # Condition on all ESM scores, count product of strict wins of ESM.
        assert not np.intersect1d(t[1],t[0]).size and not np.intersect1d(t[1],t[2]).size
        c=np.prod([np.searchsorted(np.sort(t[j]),t[1]) for j in [0,2]],axis=0)
        return 1-float(c.sum())/t.shape[1]**3
    return [dict(m=11485//k,paired=row(q[0][:,i]),independent=row(q[1][:,i]),product=product(q[0][:,i])) for i,k in enumerate([2,3,4,8,16])]
if __name__=='__main__':
    a=compare()
    for x in a:print(x['m'],x['paired']['changes'],x['independent']['wins'],x['independent']['ci'],x['product'],x['independent']['loss'])
    print('paired',a[-1]['paired']['ci'])
    (D/'triple.json').write_text(json.dumps(a,indent=2,allow_nan=False))
