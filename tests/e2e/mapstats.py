#!/usr/bin/env python3
"""Pure-Python map statistics for exported correspondences (no numpy).

usage:
  mapstats.py bary  <mapped.obj> <target.obj>           # barycentric distribution of mapped points on target
  mapstats.py diff  <mapped.obj> <reference.obj> <target.obj>   # per-vertex distance to reference, in units of target mean edge
"""
import sys, math


def load_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                p = line.split()
                V.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('f '):
                p = line.split()[1:]
                idx = [int(t.split('/')[0]) - 1 for t in p]
                for k in range(1, len(idx) - 1):
                    F.append((idx[0], idx[k], idx[k + 1]))
    return V, F


def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def norm(a): return math.sqrt(dot(a, a))


def mean_edge(V, F):
    s, n = 0.0, 0
    for (i, j, k) in F:
        for a, b in ((i, j), (j, k), (k, i)):
            s += norm(sub(V[a], V[b])); n += 1
    return s / n


def closest_bary(p, a, b, c):
    """Closest point on triangle abc to p; returns (dist2, (u,v,w)) (Ericson)."""
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    if d1 <= 0 and d2 <= 0: return dot(ap, ap), (1.0, 0.0, 0.0)
    bp = sub(p, b); d3, d4 = dot(ab, bp), dot(ac, bp)
    if d3 >= 0 and d4 <= d3: return dot(bp, bp), (0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3); q = (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])
        return dot(sub(p, q), sub(p, q)), (1 - v, v, 0.0)
    cp = sub(p, c); d5, d6 = dot(ab, cp), dot(ac, cp)
    if d6 >= 0 and d5 <= d6: return dot(cp, cp), (0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6); q = (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])
        return dot(sub(p, q), sub(p, q)), (1 - w, 0.0, w)
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = (b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2]))
        return dot(sub(p, q), sub(p, q)), (0.0, 1 - w, w)
    den = 1.0 / (va + vb + vc); v = vb * den; w = vc * den
    q = (a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w)
    return dot(sub(p, q), sub(p, q)), (1 - v - w, v, w)


def pct(xs, q):
    s = sorted(xs); return s[min(len(s) - 1, int(q * len(s)))]


def bary_stats(mapped, TV, TF):
    cents = [tuple((TV[i][d] + TV[j][d] + TV[k][d]) / 3 for d in range(3)) for (i, j, k) in TF]
    mins, dvert, offsurf = [], [], []
    h = mean_edge(TV, TF)
    for p in mapped:
        order = sorted(range(len(TF)), key=lambda f: dot(sub(p, cents[f]), sub(p, cents[f])))[:16]
        best = None
        for f in order:
            i, j, k = TF[f]
            d2, bc = closest_bary(p, TV[i], TV[j], TV[k])
            if best is None or d2 < best[0]: best = (d2, bc, f)
        d2, bc, f = best
        mins.append(min(bc)); offsurf.append(math.sqrt(d2) / h)
        dvert.append(min(norm(sub(p, TV[i])) for i in TF[f]) / h)
    n = len(mins)
    print(f"  points={n}  target mean edge h={h:.6g}")
    print(f"  off-surface distance / h : mean={sum(offsurf)/n:.4f} max={max(offsurf):.4f}")
    print(f"  min barycentric coord    : mean={sum(mins)/n:.4f} median={pct(mins,0.5):.4f}   (uniform-on-triangle expectation: mean 0.1111, median 0.0918; all-at-centroid: 0.3333)")
    print(f"  frac with min bary < 0.05: {sum(1 for m in mins if m < 0.05)/n:.4f}   (uniform expectation 0.2775)")
    print(f"  frac with min bary > 0.20: {sum(1 for m in mins if m > 0.20)/n:.4f}   (uniform expectation 0.1600)")
    print(f"  dist to nearest corner /h: mean={sum(dvert)/n:.4f} median={pct(dvert,0.5):.4f}")


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'bary':
        M, _ = load_obj(sys.argv[2]); TV, TF = load_obj(sys.argv[3])
        bary_stats(M, TV, TF)
    elif mode == 'diff':
        M, _ = load_obj(sys.argv[2]); Rf, _ = load_obj(sys.argv[3]); TV, TF = load_obj(sys.argv[4])
        h = mean_edge(TV, TF)
        d = [norm(sub(a, b)) / h for a, b in zip(M, Rf)]
        n = len(d)
        print(f"  n={n} h={h:.6g} | err/h: mean={sum(d)/n:.4f} median={pct(d,0.5):.4f} p95={pct(d,0.95):.4f} max={max(d):.4f} | frac<0.05h={sum(1 for x in d if x<0.05)/n:.3f}")
