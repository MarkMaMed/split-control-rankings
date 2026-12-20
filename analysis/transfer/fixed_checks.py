"""Validate fixed-side decisions and score summaries on saved streams."""
from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/n).read_bytes())
if __name__=='__main__':
    reference=read('joint_report.json')['rows']
    fixed=read('fixed_results.json')
    assert len(reference)==len(fixed)==100
    for x,y in zip(reference,fixed):
        assert x['tag']==y['tag'] and x['m']==y['m'] and x['four']['reference']==y['leader']
    assert [sum(x['leader']==i for x in fixed) for i in range(4)]==[5,5,90,0]
    records=read('fixed_measured.json')
    assert len(records)==3
    for r in records:
        tag=r['tag']
        with np.load(D/'matched'/(tag+'.npz')) as z:n=int(z['N'])
        with np.load(D/('fresh_'+tag+'.npz')) as z:
            i=[n//int(k) for k in z['ks']].index(r['m'])
            a=z['paired'][:,i,:,0]
        with np.load(D/('fixed_'+tag+'.npz')) as z:b=z['after'][:,i,:]
        assert a.shape==b.shape==(16384,4)
        for v,key in [(a,'primary'),(b,'fixed')]:
            assert abs((v[:,0]-v[:,2]).mean()-r[key])<1.e-12
        assert np.bincount(b.argmax(1),minlength=4).tolist()==r['counts']
    print('100 deterministic decisions and three same-measurement checks verified')
