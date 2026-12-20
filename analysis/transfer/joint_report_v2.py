"""Offline statistical replay for the multi-model workflow from verified contractions and trial scores."""
from pathlib import Path
import sys,numpy as np,json
from scipy.stats import beta
D=Path(__file__).resolve().parent;R=D.parents[1]
sys.path.insert(0,str(R/'moments'))
sys.path.insert(0,str(D.parent/'ranking'))
from intervals import aggregate
from replay import endpoints,lambdas
if not __debug__:raise RuntimeError
read=lambda p:json.loads((D/p).read_bytes())
K=1200;looks=[1024,2048,4096,8192,16384];ks=[2,3,4,8,16]
def low(s,a,m):
    c,w=aggregate(s,m)
    L=c[:,None]-c;W=w[:,None]+w
    if a is None:return L-W
    _,r,u=a.transpose(2,0,1)
    z=(u[:,:,None]+u[:,None,:]+r[:,:,None]-r[:,None,:])/W
    assert (z>=0).all()
    with np.errstate(divide='ignore'):g=np.log(z[None]+lambdas[:,None,None,None]).sum(1)
    return L+W*(endpoints(g,len(a),K)-1)
def identify(A,h):
    L=A[:h,:h].copy()-1e-10;np.fill_diagonal(L,np.inf)
    z=L.min(1)
    return (int(z.argmax()) if z.max()>0 else None,float(z.max()))
def rates(a,ref):
    x=a.argmax(1);n=len(x);assert n==1024 and np.all((a==a.max(1)[:,None]).sum(1)==1)
    changes=int((x!=ref.argmax()).sum())
    tail=.05/(2*400)
    ci=[float(beta.ppf(tail,changes,n-changes+1)) if changes else 0.,float(beta.isf(tail,changes+1,n-changes)) if changes<n else 1.]
    return dict(n=changes,loss=float((ref.max()-ref[x]).mean()),ci=ci)
def proof(s,tag,cert,info,aux):
    v=s['separation']>1e-8;mask=~v
    if tag in aux:
        idx=aux[tag]['idx'];assert mask[-1,idx] and aux[tag]['relative']>1e-8
        mask[-1,idx]=False
    p=cert[tag][mask]
    assert len(p)==info[tag]['dyadic'] and (p[:,2]>p[:,3]).all() and (p[:,0]>=0).all()
    b=cert[tag.split('_')[0]+'_exp']
    for i,j,bit,mx in p:
        assert i!=j and int(mx)==int(max(b[i],b[j]))+max((n&-n).bit_length()-1 for n in [int(s['N'])//k for k in ks])
def run():
    path=D/'matched'
    first=read('cross_results.json')['rows'];first.update(read('cross_extra.json')['rows'])
    assert len(first)==20
    cert=dict(np.load(D/'support_proof.npz'));info=read('support_recheck.json');aux=read('extra_two.json')
    out=[];count=0
    for tag,items in sorted(first.items()):
        s=dict(np.load(path/(tag+'.npz')))
        proof(s,tag,cert,info,aux)
        ref=(s['ip'][:-1]/np.sqrt(s['sq'][:-1]*s['sq'][-1:])).mean(1)
        x=dict(np.load(path/(tag+'_samples.npz')))
        assert x['error']<1e-10
        extra=[i for i,t in enumerate(items) if t['four']['winner']==None]
        if extra:
            q=dict(np.load(path/(tag+'_continuation.npz')))
            assert q['indices'].tolist()==extra and q['error']<1e-10
        for i,v in enumerate(items):
            m=v['m'];assert m==int(s['N'])//ks[i]
            scores=x['paired'][:,i]
            A=low(s,None,m);B=low(s,scores,m)
            np.testing.assert_allclose(B,v['lower'],atol=1e-11,rtol=0)
            seq=[B]
            if i in extra:
                count+=1
                a=np.concatenate([scores,q['values'][:,extra.index(i)]])
                assert len(a)==16384
                for t in looks[1:]:seq.append(low(s,a[:t],m))
            C=np.max(seq,axis=0)
            assert (C+C.T).max()<1.e-9
            rec=dict(tag=tag,m=m,k=ks[i],reference=ref.tolist(),lower=C.tolist(),looks=[identify(l,4)[0] for l in seq])
            for col,h in [('three',3),('four',4)]:
                w=ref[:h].argmax()
                p=rates(scores[:,:h,0],ref[:h]);u=rates(x['independent'][:,i,:h],ref[:h])
                assert p['n']==v[col]['paired']['changes'] and u['n']==v[col]['independent']['changes']
                assert abs(p['loss']-v[col]['paired']['loss'])<1e-12 and abs(u['loss']-v[col]['independent']['loss'])<1e-12
                trend=1 if u['ci'][0]>p['ci'][1] else (-1 if p['ci'][0]>u['ci'][1] else 0)
                j,g=identify(C,h)
                assert identify(B,h)[0]==v[col]['winner']
                y=[max(0.,max(C[k,w]-1e-10 for k in range(h) if k!=w)),max(0.,max(-C[w,k]+1e-10 for k in range(h) if k!=w))]
                rec[col]=dict(reference=int(w),base=identify(A,h)[0],first=identify(B,h)[0],winner=j,margin=g,paired=p,independent=u,paired_reduces=trend,incumbent_interval=y)
            out.append(rec)
    assert len(out)==100 and count==7
    summary={}
    for col in ['three','four']:
        a=[r[col] for r in out]
        summary[col]=dict(resolved=[sum(z[k] is not None for z in a) for k in ['base','first','winner']],
            winner_counts=[sum(z['winner']==j for z in a) for j in range(4)],
            reference_not_winner=sum(z['winner'] is not None and z['winner']!=z['reference'] for z in a),
            improved=[sum(z['paired_reduces']==j for z in a) for j in [1,-1,0]],
            improvement_hurdle=[sum(z['incumbent_interval'][0]>e for z in a) for e in [.001,.005,.01]],
            incumbent_sufficient=[sum(z['incumbent_interval'][1]<=e for z in a) for e in [.001,.005,.01]],
            min_margin=min(z['margin'] for z in a))
    print(summary)
    for r in out:
        if len(r['looks'])>1:print(r['tag'],r['m'],r['looks'],round(r['four']['margin'],7))
    (D/'joint_report.json').write_text(json.dumps(dict(summary=summary,rows=out),allow_nan=False,indent=2,default=lambda x:x.item()))
if __name__=='__main__':run()
