"""Recenter the calibrated forecasts at the measured float64 pool for split scoring."""
from pathlib import Path
import numpy as np,sys,json
D=Path(__file__).resolve().parent
P=D.parent/'private'
sys.path.insert(0,str(D.parents[1]/'moments'))
from intervals import aggregate
def dot(a,b):return (a*b).sum(-1)
def center(a):return a-a.mean(-1,keepdims=True)
def main():
    assert json.loads((D.parent/'alignment.json').read_text())['passed']
    weights=np.array(json.loads((D/'scalars.json').read_text())['adamson'])
    assert np.isfinite(weights).all() and weights.shape==(2,2) and weights.min()>0
    C=np.load(P/'C.npy').astype(float)
    n,p=C.shape
    ref=C.mean(0);Z=center(C-ref)
    original=dict(np.load(D.parent/'moments.npz'))
    assert int(original['N'])==n and p==5060
    x=[]
    for f in (1,2):
        y=np.fromfile(P/f'{f}_actual.bin','<f8').reshape(76,p)
        pred=np.stack([np.fromfile(P/f'{f}_{v}.bin','<f8').reshape(21,p) for v in ('gears','scgpt')])
        changed=y[0]+weights[f-1,:,None,None]*(pred-y[0])
        x.append(np.concatenate([pred,changed,y[None,55:]]))
    H=center(np.stack(x)-ref)
    q=(H.reshape(-1,p)@Z.T).reshape(*H.shape[:-1],n)
    sq=dot(H,H);m=n//16
    assert 1<=m<=n//2 and np.isfinite(sq).all() and np.min(sq)>0
    sep=1-np.partition(q,-m,axis=-1)[...,-m:].mean(-1)/sq
    weak=sep<1.e-7
    print('self witness insufficient',int(weak.sum()))
    if weak.any():
        from scipy.linalg import cho_factor,cho_solve
        gram=Z.T@Z
        gram.flat[::p+1]+=1.e-3
        w=cho_solve(cho_factor(gram),H[weak].T).T
        wx=dot(w,H[weak]); assert np.min(wx)>0
        extra=(wx-np.partition(w@Z.T,-m,axis=1)[:,-m:].mean(1))/(np.linalg.norm(w,axis=1)*np.sqrt(sq[weak]))
        sep[weak]=np.maximum(sep[weak],extra)
    # Conservative numerical screening, not interval arithmetic.
    eps=np.finfo(float).eps
    guard=64*(p+m)*eps*(1+np.linalg.norm(Z,axis=1).max()/np.sqrt(sq.min()))
    assert np.isfinite(sep).all() and sep.min()>guard
    print('minimum relative lower bound',sep.min(),'screen',guard)
    if not (sep>1e-8).all():raise ValueError('Missing separation')
    s={k:original[k] for k in ['N','T','K','MM']}
    s.update(sq=sq,ip=dot(H,H[:,-1:]),mx=dot(q,q),mc=dot(q,q[:,-1:]),third=H@(Z.T@dot(Z,Z)),sep=sep)
    for key in ['sq','ip','mx','mc','third']:
        np.testing.assert_allclose(s[key][:,[0,1,-1]],original[key][:,[0,1,-1]],atol=1e-8,rtol=1e-10)
    np.savez_compressed(D/'adamson_scores_v3.npz',**s)
def replay():
    s=dict(np.load(D/'adamson_scores_v3.npz'))
    assert (s['sep']>1e-8).all()
    n=int(s['N'])
    ref=(s['ip'][:,:4]/np.sqrt(s['sq'][:,:4]*s['sq'][:,4:])).mean(-1)
    rows=[]
    for k in (2,3,4,8,16):
        v,r=aggregate(s,n//k)
        for j in range(2):
            def diff(h):
                a=v[j,h]-v[j,h+1];b=r[j,h]+r[j,h+1]+1e-10
                return [float(a-b),float(a+b)]
            rows.append(dict(fold=j+1,m=n//k,raw=diff(0),calibrated=diff(2)))
    report=dict(fixed=ref.tolist(),min_sep=float(s['sep'].min()),rows=rows)
    (D/'adamson_grid_v3.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for t in rows:print(t['fold'],t['m'],np.round([t['raw'],t['calibrated']],5).tolist())
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    if '--raw' in sys.argv:main()
    replay()
