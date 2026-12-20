"""A finite bound on undefined-row probability for a random subset."""
from pathlib import Path
import numpy as np,math,sys,json
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/'moments'))
def fullrank(M):
    # Integer minor. Nonzero determinant modulo a prime suffices over the reals.
    p=1000003
    assert all(p%i for i in range(2,1001))
    A=M.copy()%p
    assert A.dtype==np.int64
    ans=1
    for i in range(len(A)):
        z=np.flatnonzero(A[i:,i])
        if not z.size:return 0
        if z[0]:
            A[[i,i+z[0]]]=A[[i+z[0],i]];ans=-ans
        lead=int(A[i,i]);ans=(ans*lead)%p
        c=(A[i+1:,i]*pow(lead,-1,p))%p
        A[i+1:,i:]=(A[i+1:,i:]-c[:,None]*A[i,i:])%p
    return ans
def probability(n,m,t):
    # If orientation is identifiable, an index pair contributes (1+x+x^2).
    coeff=[1]
    for _ in range(t):
        a=[0]*(len(coeff)+2)
        for j,c in enumerate(coeff):a[j]+=c;a[j+1]+=c;a[j+2]+=c
        coeff=a
    return sum(c*math.comb(n-2*t,m-i) for i,c in enumerate(coeff) if 0<=m-i<=n-2*t)/math.comb(n,m)
