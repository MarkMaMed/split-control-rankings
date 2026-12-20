"""Replay conditional comparisons using aggregate moments and trial means only."""
from pathlib import Path
import sys, json, itertools
import numpy as np
from coupling_v3 import audit
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'moments'))
from intervals import aggregate
if not __debug__:raise RuntimeError('Enable assertions')
def estimates(s,m):
    n=int(s['N'])
    rho=(n-m)/(m*n*(n-1));t=-1/(n*(n-1))
    x=lambda u:u[:,:-1]
    y=lambda u:u[:,-1:]
    xx=x(s['mx']);yy=y(s['mx']);xy=x(s['mc']);a=x(s['sq']);b=y(s['sq']);ip=x(s['ip'])
    def plain(e):return (ip/np.sqrt((a+e)*(b+e))).mean(-1)
    full=plain(0);proxy=plain(s['T']/(n*m))
    A=a+rho*s['T'];B=b+rho*s['T'];den=np.sqrt(A*B)
    q=(ip+t*s['T'])/den
    second=q*(1.5*rho*(xx/A**2+yy/B**2)+t*xy/(A*B))-(rho*xy*(1/A+1/B)+t*(xx/A+yy/B))/den
    return full,proxy,(q+second).mean(-1)
def pair(s,i,j,cent,r,full,proxy,eq):
    diff=s[:,i]-s[:,j]
    vals=[float(u[i]-u[j]) for u in (full,proxy,eq,cent)]
    w=float(r[i]+r[j]+1.e-10)
    return dict(i=i,j=j,full=vals[0],proxy=vals[1],eq=vals[2],interval=[vals[3]-w,vals[3]+w],
        sample=float(diff.mean()),se=float(diff.std(ddof=1)/np.sqrt(len(diff))),
        win=int((diff>0).sum()),above=int((diff>.005).sum()),below=int((diff<-.005).sum()))
def main():
    a=dict(np.load(D/'draws.npz'));s=dict(np.load(D/'moments.npz'))
    scores=a['scores'];names=s['names'].tolist()
    assert a['names'].tolist()==names==['gears','scgpt','mean54','mean55','lpm_selftrained','lpm_randomPertEmb','lpm_randomGeneEmb','lpm_gearsPertEmb']
    assert scores.shape==(2000,5,2,2,len(names)) and np.isfinite(scores).all()
    assert a['direct_max']<1e-10 and s['sep'].min()>1e-8
    sets={'specified':[0,1,2],'with_archive_mean':[0,1,3],'screened':[1,2,3,4,5,6,7],'complete':list(range(8))}
    out=[]
    for k,m in enumerate(a['m']):
        assert m==int(s['N'])//(2,3,4,8,16)[k]
        full,proxy,eq=estimates(s,int(m))
        center,r=aggregate(s,int(m))
        for f in (0,1):
            t=scores[:,k,:,f];x=t.mean(1)
            pairs=[pair(x,i,j,center[f],r[f],full[f],proxy[f],eq[f]) for i,j in itertools.combinations(range(len(names)),2)]
            grp={}
            for key,idx in sets.items():
                h=np.array(idx);j=h[center[f,h].argmax()]
                lo=center[f,j]-r[f,j]-max(center[f,g]+r[f,g] for g in h if g!=j)-1e-10
                grp[key]=dict(certified=names[j] if lo>0 else None,lower_lead=float(lo))
                for role,w in [('one',t[:,0]),('both',x)]:
                    grp[key][role]=audit(w[:,h],full[f,h],[names[g] for g in idx])
            one=grp['specified']['both']
            print(f+1,int(m),*[round(float(z),6) for z in (pairs[0]['full'],pairs[0]['sample'],pairs[0]['se'],*pairs[0]['interval'])],
                  one['leader'],one['mean_leader'],one['paired']['wins'],round(one['product']['rate'][0],4),grp['screened']['both']['mean_leader'])
            out.append(dict(fold=f+1,m=int(m),groups=grp,pairs=pairs))
    rows=[p for t in out for p in t['pairs']]
    errors={key:float(np.mean([abs(p['sample']-p[key]) for p in rows])) for key in ('eq','proxy')}
    result=dict(N=int(s['N']),n_checks=int(a['n_checks']),max_error=float(a['direct_max']),
                min_sep=float(s['sep'].min()),names=names,draws=2000,settings=out,mae=errors)
    (D/'adamson.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('MAE',errors,'checks',result['n_checks'],result['max_error'])
if __name__=='__main__':main()
