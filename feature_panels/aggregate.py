"""All checks are conditional on the frozen banks. No independent-cohort inference."""
import numpy as np,json,itertools
from pathlib import Path
d=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Verification requires assertions.')
def margins(x,tol=2e-10):
    if x.ndim!=2 or min(x.shape)<2:raise ValueError("Expected at least two models and two draws")
    if not np.isfinite(x).all() or np.any(np.sort(x,axis=0)[-1]-np.sort(x,axis=0)[-2]<=tol):raise ValueError('Unresolved first place')
    v=x[0]-x[1];mu=x.mean(-1)
    if not np.isfinite(mu).all() or np.diff(np.sort(mu)[-2:])[0]<=tol:raise ValueError("Unresolved mean leader")
    # Count any unresolved pair in each draw, including ties below first place.
    any_close=np.any(np.diff(np.sort(x,axis=0),axis=0)<=tol,axis=0)
    return dict(mean=mu.tolist(),leader=int(mu.argmax()),wins=np.bincount(x.argmax(0),minlength=len(x)).tolist(),
        gap=float(v.mean()),se=float(v.std(ddof=1)/np.sqrt(len(v))),near_tie=int(any_close.sum()))
