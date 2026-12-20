"""Exploratory decision analysis, conditional on a single pre-existing confidence event.
No optimization solver. Split 1. All tests reuse the original full-width bounds.
"""
from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
def audit(t):
    a=np.load(D/f"checkpoint_{max(8,t)}.npz")
    L=(a['lower'] if t else a['center']-a['radius'])[:,0].copy()-1.e-10
    L[:,np.arange(3),np.arange(3)]=0
    U=-L.swapaxes(-1,-2)
    assert np.all(L<=U) and np.all(L[:,:2,2]>0)
    # If one deterministic index must serve every budget.
    lo=L.max((0,1));hi=U.max((0,1))
    # G at 454, S at 909. Any fixed mixture faces at least this dual value.
    x=L[0,0,1];y=L[-1,1,0]
    assert x>0 and y>0
    q=y/(x+y)
    dual=q*L[0,0]+(1-q)*L[-1,1]
    assert dual[2]>=dual[0]-1.e-12
    assert abs(min(dual)-x*y/(x+y))<1.e-12
    # Strongest of the two opposing endpoint roles over the whole grid.
    X=L[:,0,1].max();Y=L[:,1,0].max()
    # F is dominated at every budget and can be replaced by G. 
    # Thus a mixture supported on G and S suffices. With p on G the worst cost
    # is max{(1-p) max_m Delta_GS, p max_m Delta_SG}.
    A=U[:,0,1].max();B=U[:,1,0].max()
    p=A/(A+B)
    mix=np.array([p,1-p,0.])
    robust=float((U@mix).max())
    assert abs(robust-A*B/(A+B))<1e-12
    assert abs(lo.min()-min(X,Y))<1e-12 and abs(hi.min()-min(A,B))<1e-12
    # A curator is told the budget before choosing, allowing one winner per m.
    costs=U.max(1)
    deterministic=costs.min(1)
    a=U[:,0,1].clip(min=0);b=U[:,1,0].clip(min=0)
    assert (a+b>0).all()
    prob=a/(a+b)
    policy=np.column_stack([prob,1-prob,np.zeros_like(prob)])
    regret=np.einsum('bij,bj->bi',U,policy).max(1)
    np.testing.assert_allclose(regret,a*b/(a+b),atol=1e-13)
    assert np.all(regret<=deterministic+1e-12)
    return dict(trials=t,each_fixed=list(zip(lo.tolist(),hi.tolist())),best_fixed=[float(lo.min()),float(hi.min())],
                fixed_mixture=[float(X*Y/(X+Y)),robust],p_G=float(p),
                two_endpoint_lower=float(dual.min()),dual_q=float(q),
                size_aware_upper=float(deterministic.max()),size_aware_mixed_upper=float(regret.max()),
                worst_size=int(454+deterministic.argmax()),mixed_worst_size=int(454+regret.argmax()),
                last_adversarial_sizes=[int(454+L[:,0,1].argmax()),int(454+L[:,1,0].argmax())])
if __name__=='__main__':
    if not __debug__:raise RuntimeError()
    rows=[audit(t) for t in [0,8,16,32,64,128,256,512,1024]]
    for x in rows[::4]+[rows[-2]]:print(x)
    dest=D/'budget_value.json'
    obj=json.dumps(rows,allow_nan=False,indent=2)
    if dest.exists():assert json.loads(dest.read_text())==rows
    else:dest.write_text(obj)
