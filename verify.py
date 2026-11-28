#!/usr/bin/env python3
"""Five-qubit code support certificate (exact) and optional floating-point stress test.
Python 3 standard library for the certificate; NumPy/SciPy for --numeric.
This checks the discrete input to the analytic proof, not a substitute for it.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, product

P = 'IXYZ'
G = ('XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ')
BITS = {'I': (0,0), 'X': (1,0), 'Y': (1,1), 'Z': (0,1)}
def anti(p,q):
    return sum(BITS[a][0]*BITS[b][1]+BITS[a][1]*BITS[b][0] for a,b in zip(p,q))%2

def support(p): return tuple(i for i,a in enumerate(p) if a!='I')
def restrict(p,S): return ''.join(p[i] for i in S)

def require(condition):
    if not condition: raise AssertionError('certificate failed')

def certificate():
    normal=[]
    for a in product(P, repeat=5):
        p=''.join(a)
        if any(anti(p,g) for g in G): continue
        c=('I','X','Z','Y')[anti(p,'ZZZZZ')+2*anti(p,'XXXXX')]
        normal.append((p,c))
    require(len(normal)==64)
    require(Counter(len(support(p)) for p,c in normal)=={0:1,3:30,4:15,5:18})
    require(Counter(c for p,c in normal)==dict.fromkeys(P,16))
    for w in (3,4):
        for S in combinations(range(5),w):
            rows=[(p,c) for p,c in normal if support(p)==S]
            require(len(rows)==3)
            require(sorted(c for p,c in rows)==list('XYZ' if w==3 else 'III'))
            require(all({p[i] for p,c in rows}==set('XYZ') for i in S))
    full=[(p,c) for p,c in normal if len(support(p))==5]
    require(Counter(c for p,c in full)==dict.fromkeys('XYZ',6))
    for S in combinations(range(5),3):
        J=tuple(i for i in range(5) if i not in S)
        require(len({restrict(p,S) for p,c in full})==18)
        groups=defaultdict(list)
        for p,c in full: groups[restrict(p,J)].append((p,c))
        require(len(groups)==9 and all(len(v)==2 for v in groups.values()))
        require(Counter(''.join(sorted(c for p,c in v)) for v in groups.values())=={'XY':3,'XZ':3,'YZ':3})
        require(all(all(v[0][0][i]!=v[1][0][i] for i in S) for v in groups.values()))
    print('PASS: normalizer, all 15 weight-three/four supports, all 10 weight-five flattenings.')
    return normal

def numeric():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scipy.optimize import minimize
    # Build signed Pauli coefficients directly from the stabilizer generators.
    mul={(a,'I'):(1,a) for a in P}|{('I',a):(1,a) for a in P}|{(a,a):(1,'I') for a in P}
    for a,b,c in [('X','Y','Z'),('Y','Z','X'),('Z','X','Y')]:
        mul[a,b]=(1j,c);mul[b,a]=(-1j,c)
    def mult(t,u):
        terms=[mul[a,b] for a,b in zip(t[1],u[1])]
        return t[0]*u[0]*np.prod([v[0] for v in terms]), ''.join(v[1] for v in terms)
    stab=[(1,'IIIII')]
    for g in G:stab += [mult(t,(1,g)) for t in stab]
    coeff=np.zeros((4,)+(4,)*5)
    for k,c in enumerate(P):
        for t in stab:
            s,p=mult(t,(1,c*5))
            require(abs(s.imag)<1e-12)
            coeff[(k,)+tuple(P.index(a) for a in p)]=s.real
    def transform(T,R):
        for i in range(5):
            A=np.eye(4);A[1:,1:]=R[i]
            T=np.moveaxis(np.tensordot(A,T,axes=(1,i)),0,i)
        return T
    def value(T,R):return np.sum(transform(T,R)**4)
    rng=np.random.default_rng(47)
    blocks=[(S,tuple(slice(1,None) if i in S else 0 for i in range(5))) for k in (3,4,5) for S in combinations(range(5),k)]
    worst=-np.inf
    for j in range(1000):
        b=rng.normal(size=3);b/=np.linalg.norm(b);q=sum(b**4)
        T=np.einsum('i,iabcde->abcde',[1,*b],coeff)
        require(abs(np.sum(T**4)-(16+16*q))<1e-10)
        R=Rotation.random(5,random_state=rng).as_matrix() if j%2 else Rotation.from_rotvec(rng.normal(size=(5,3))*10**rng.uniform(-4,0)).as_matrix()
        D=np.sum(3-np.sum(R**4,axis=(1,2)))
        F=transform(T,R)
        cap=16+16*q-(0.3*D if D<=2.5 else D-2)
        require(np.sum(F**4)<=cap+1e-9)
        worst=max(worst,np.sum(F**4)-(16+16*q))
        for S,idx in blocks:
            f=np.sum(F[idx]**4)
            if len(S)==3: require(f<=q+1e-9)
            if len(S)==4: require(f<=3-max(3-np.sum(R[i]**4) for i in S)+1e-9)
    print(f'PASS: 1000 random/near-identity rotations, robust upper bound; largest raw excess {worst:.3g}.')
    for b in (np.array([1,1,0])/np.sqrt(2),np.ones(3)/np.sqrt(3),np.array([1,2,3])/np.sqrt(14)):
        T=np.einsum('i,iabcde->abcde',[1,*b],coeff)
        raw=np.sum(T**4)
        def obj(a):return -value(T,Rotation.from_rotvec(a.reshape(5,3)).as_matrix())
        vals=[]
        for j in range(8):
            res=minimize(obj,rng.normal(size=15),method='L-BFGS-B',options={'maxiter':200,'ftol':1e-10})
            vals.append(-res.fun)
        require(max(vals)<=raw+1e-7)
        print('Optimization:', b, 'raw=',raw,'best=',max(vals),'worst=',min(vals))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--numeric',action='store_true');args=parser.parse_args()
    certificate()
    if args.numeric:numeric()
