#!/usr/bin/env python3
"""procrustes.py <moving.obj> <fixed.obj> : similarity-align moving to fixed (same vertex indexing, Horn quaternion method),
report residual per-vertex distance in units of fixed mean edge length."""
import sys, math
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapstats import load_obj, mean_edge, pct

def align(P, Q):
    n = len(P)
    cp = [sum(p[d] for p in P)/n for d in range(3)]; cq = [sum(q[d] for q in Q)/n for d in range(3)]
    A = [[p[d]-cp[d] for d in range(3)] for p in P]; B = [[q[d]-cq[d] for d in range(3)] for q in Q]
    S = [[sum(a[i]*b[j] for a, b in zip(A, B)) for j in range(3)] for i in range(3)]
    N = [[S[0][0]+S[1][1]+S[2][2], S[1][2]-S[2][1], S[2][0]-S[0][2], S[0][1]-S[1][0]],
         [S[1][2]-S[2][1], S[0][0]-S[1][1]-S[2][2], S[0][1]+S[1][0], S[2][0]+S[0][2]],
         [S[2][0]-S[0][2], S[0][1]+S[1][0], -S[0][0]+S[1][1]-S[2][2], S[1][2]+S[2][1]],
         [S[0][1]-S[1][0], S[2][0]+S[0][2], S[1][2]+S[2][1], -S[0][0]-S[1][1]+S[2][2]]]
    shift = sum(abs(x) for r in N for x in r)
    q = [1.0, 0.1, 0.2, 0.3]
    for _ in range(3000):
        w = [sum(N[i][j]*q[j] for j in range(4)) + shift*q[i] for i in range(4)]
        nrm = math.sqrt(sum(x*x for x in w)); q = [x/nrm for x in w]
    w, x, y, z = q
    R = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    RA = [[sum(R[i][k]*a[k] for k in range(3)) for i in range(3)] for a in A]
    s = sum(sum(ra[d]*b[d] for d in range(3)) for ra, b in zip(RA, B)) / sum(sum(a[d]*a[d] for d in range(3)) for a in A)
    return [[s*ra[d]+cq[d] for d in range(3)] for ra in RA], s

if __name__ == '__main__':
    P, _ = load_obj(sys.argv[1]); Q, F = load_obj(sys.argv[2])
    PA, s = align(P, Q); h = mean_edge(Q, F)
    d = [math.dist(a, b)/h for a, b in zip(PA, Q)]
    print(f"scale={s:.4f} | residual/h: mean={sum(d)/len(d):.4f} median={pct(d,0.5):.4f} p95={pct(d,0.95):.4f} max={max(d):.4f}")
