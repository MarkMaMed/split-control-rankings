"""Conditional MC intervals across all planned means. The target is a disjoint score reference."""
from pathlib import Path
import sys,numpy as np,itertools,json
from scipy.stats import norm
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('enable assertions')
def run():
    out=[];qc=[];conf=float(norm.isf(.05/(1920*2)))
    for g,design in enumerate(['uniform','lane']):
        for r in range(8):
            z=np.load(D/f'd{g}_{r}.npz')
            x=z['streams'];a=z['ref'];names=z['names'].tolist()
            assert x.shape==(3,1000,2,2,5,3) and np.isfinite(x).all() and a.shape==(2,5,3)
            assert z['kind']==g and z['r']==r and z['checks']==180 and z['max_error']<1.e-10
            assert z['lam'].min()>0 and z['sizes'].sum()==7275
            qc.append(dict(group=design,r=r,sizes=z['sizes'].tolist(),coefficients=z['lam'].tolist(),n=int(z['checks']),max_error=float(z['max_error'])))
            for f in range(5):
                for b,bank in enumerate(['raw','calibrated']):
                    full=a[b,f];leader=full.argmax()
                    assert np.sum(full==full.max())==1
                    for j,m in enumerate((454,909)):
                        t=x[:,:,j,b,f]
                        for key,w in [('paired',t[0]),('independent',np.column_stack([t[h,:,h] for h in range(3)]))]:
                            sample=w.mean(0);top=int(sample.argmax())
                            wins=w.argmax(1);d=np.delete(w,leader,axis=1).max(1)-w[:,leader]
                            assert min(abs(d))>1e-12 and min(abs(d-.005))>1e-12
                            loss=full[leader]-full[wins]
                            bounds=[];separated=True
                            for i,k in itertools.combinations(range(3),2):
                                v=w[:,i]-w[:,k];h=float(conf*v.std(ddof=1)/np.sqrt(len(v)))
                                lower=float(v.mean()-h);upper=float(v.mean()+h)
                                bounds.append([i,k,lower,upper])
                                if (top==i and lower<=0) or (top==k and upper>=0):separated=False
                            out.append(dict(group=design,r=r,fold=f+1,m=m,bank=bank,draw=key,reference=full.tolist(),
                                leader=names[leader],mean=sample.tolist(),bounds=bounds,mean_winner=names[top],
                                resolved=names[top] if separated else None,changed=int(sum(d>0)),large=int(sum(d>.005)),
                                wins=np.bincount(wins,minlength=3).tolist(),loss=float(loss.mean()),se_loss=float(loss.std(ddof=1)/np.sqrt(len(loss)))))
    assert len(out)==640 and sum(len(r['bounds']) for r in out)==1920
    def subset(**kw):
        return [s for s in out if all(s[k]==v for k,v in kw.items())]
    tab=[]
    for f,g,b,d in itertools.product(range(1,6),['uniform','lane'],['raw','calibrated'],['paired','independent']):
        t=subset(fold=f,group=g,bank=b,draw=d)
        assert len(t)==16
        z=[sorted([v for v in t if v['r']==h],key=lambda s:s['m']) for h in range(8)]
        rates=[dict(m=m,changes=sum(x[j]['changed'] for x in z),large=sum(x[j]['large'] for x in z),
                    mean_loss=float(np.mean([x[j]['loss'] for x in z]))) for j,m in enumerate((454,909))]
        pairs=[(x[0]['resolved'],x[1]['resolved']) for x in z]
        flips=sum(l!=h for l,h in pairs if l and h)
        open_n=sum(not (l and h) for l,h in pairs)
        shift=sum(x[0]['leader']!=subset(fold=f,group=g,bank='raw',draw=d,m=454,r=x[0]['r'])[0]['leader'] for x in z)
        tab.append(dict(fold=f,group=g,bank=b,draw=d,flips=flips,unresolved=open_n,reference_changes=shift,results=rates))
        if f==1 or flips or open_n or shift:print(f,g,b,d,flips,open_n,shift,[(v['changes'],round(v['mean_loss'],6)) for v in rates])
    (D/'summary.json').write_text(json.dumps(dict(models=names,quality=qc,critical=conf,rows=out,summary=tab),allow_nan=False,indent=2))
if __name__=='__main__':run()
