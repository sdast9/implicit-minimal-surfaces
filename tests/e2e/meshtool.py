#!/usr/bin/env python3
"""Pure-Python mesh helpers for black-box CLI experiments (no numpy).

  meshtool.py xform  in.obj out.obj  rx ry rz  scale  tx ty tz  [mirror]   # rotate (rad, XYZ), scale, translate; 'mirror' negates x first and flips faces
  meshtool.py unxform in.obj out.obj rx ry rz  scale  tx ty tz  [mirror]   # inverse of the above on vertex positions only
  meshtool.py vtk    in.obj out.vtk  <legacy_ascii|v51_ascii|legacy_crlf|quads_ascii>
  meshtool.py readvtk in.vtk out.obj            # legacy BINARY/ASCII polydata -> obj (triangles)
  meshtool.py shuffle in.obj out.obj seed       # random vertex + face permutation; writes out.obj.perm (new index of each old vertex)
"""
import sys, math, struct, random


def load_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                p = line.split(); V.append([float(p[1]), float(p[2]), float(p[3])])
            elif line.startswith('f '):
                F.append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
    return V, F


def save_obj(path, V, F):
    with open(path, 'w') as fh:
        for v in V: fh.write('v %.9g %.9g %.9g\n' % tuple(v))
        for f in F: fh.write('f ' + ' '.join(str(i + 1) for i in f) + '\n')


def rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    Rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
    mm = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mm(Rz, mm(Ry, Rx))


def apply(R, v): return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


def main():
    mode = sys.argv[1]
    if mode in ('xform', 'unxform'):
        V, F = load_obj(sys.argv[2])
        rx, ry, rz, s, tx, ty, tz = map(float, sys.argv[4:11])
        mirror = len(sys.argv) > 11 and sys.argv[11] == 'mirror'
        R = rot(rx, ry, rz)
        if mode == 'xform':
            out = []
            for v in V:
                if mirror: v = [-v[0], v[1], v[2]]
                w = apply(R, v); out.append([s * w[0] + tx, s * w[1] + ty, s * w[2] + tz])
            if mirror: F = [list(reversed(f)) for f in F]
        else:
            Rt = [[R[j][i] for j in range(3)] for i in range(3)]
            out = []
            for v in V:
                w = apply(Rt, [(v[0] - tx) / s, (v[1] - ty) / s, (v[2] - tz) / s])
                if mirror: w = [-w[0], w[1], w[2]]
                out.append(w)
        save_obj(sys.argv[3], out, F)
    elif mode == 'vtk':
        V, F = load_obj(sys.argv[2]); kind = sys.argv[4]
        nl = '\r\n' if kind == 'legacy_crlf' else '\n'
        L = []
        if kind == 'v51_ascii':
            L += ['# vtk DataFile Version 5.1', 'vtk output', 'ASCII', 'DATASET POLYDATA', 'POINTS %d float' % len(V)]
            L += ['%.9g %.9g %.9g' % tuple(v) for v in V]
            L += ['POLYGONS %d %d' % (len(F) + 1, sum(len(f) for f in F)), 'OFFSETS vtktypeint64']
            off, offs = 0, ['0']
            for f in F: off += len(f); offs.append(str(off))
            L += [' '.join(offs), 'CONNECTIVITY vtktypeint64', ' '.join(str(i) for f in F for i in f)]
        else:
            if kind == 'quads_ascii':
                # merge consecutive triangle pairs sharing an edge into quads where trivially possible (else keep tris)
                G = []
                i = 0
                while i < len(F):
                    if i + 1 < len(F):
                        a, b = F[i], F[i + 1]; sh = set(a) & set(b)
                        if len(sh) == 2:
                            k = [x for x in a if x not in sh][0]; ia = a.index(k)
                            a2 = a[ia:] + a[:ia]  # k, s1, s2
                            o = [x for x in b if x not in sh][0]
                            G.append([a2[0], a2[1], o, a2[2]]); i += 2; continue
                    G.append(F[i]); i += 1
                F = G
            L += ['# vtk DataFile Version 4.2', '3D Slicer output. SPACE=LPS', 'ASCII', 'DATASET POLYDATA', 'POINTS %d float' % len(V)]
            L += ['%.9g %.9g %.9g' % tuple(v) for v in V]
            L += ['POLYGONS %d %d' % (len(F), sum(len(f) + 1 for f in F))]
            L += ['%d %s' % (len(f), ' '.join(str(i) for i in f)) for f in F]
        with open(sys.argv[3], 'w', newline='') as fh: fh.write(nl.join(L) + nl)
    elif mode == 'readvtk':
        data = open(sys.argv[2], 'rb').read()
        # header lines
        pos = 0; lines = []
        for _ in range(4):
            e = data.index(b'\n', pos); lines.append(data[pos:e].decode('latin1').strip()); pos = e + 1
        binary = lines[2].upper() == 'BINARY'
        e = data.index(b'\n', pos); tok = data[pos:e].split(); pos = e + 1
        assert tok[0] == b'POINTS', tok
        n = int(tok[1]); dt = tok[2].decode()
        if binary:
            fmt, sz = ('>f', 4) if dt == 'float' else ('>d', 8)
            vals = struct.unpack('>%d%s' % (3 * n, fmt[1]), data[pos:pos + 3 * n * sz]); pos += 3 * n * sz
            V = [list(vals[3 * i:3 * i + 3]) for i in range(n)]
            while data[pos:pos + 1] in (b'\n', b'\r', b' '): pos += 1
            e = data.index(b'\n', pos); tok = data[pos:e].split(); pos = e + 1
            assert tok[0] == b'POLYGONS', tok
            nc, tot = int(tok[1]), int(tok[2])
            ints = struct.unpack('>%di' % tot, data[pos:pos + 4 * tot])
            F, k = [], 0
            for _ in range(nc):
                m = ints[k]; F.append(list(ints[k + 1:k + 1 + m])); k += m + 1
        else:
            toks = data[pos:].split(); V = [[float(toks[3 * i + d]) for d in range(3)] for i in range(n)]
            k = 3 * n; assert toks[k] == b'POLYGONS'; nc = int(toks[k + 1]); k += 3; F = []
            for _ in range(nc):
                m = int(toks[k]); F.append([int(x) for x in toks[k + 1:k + 1 + m]]); k += m + 1
        save_obj(sys.argv[3], V, F)
        print('read', len(V), 'verts', len(F), 'faces; header:', lines[:3])
    elif mode == 'shuffle':
        V, F = load_obj(sys.argv[2]); rng = random.Random(int(sys.argv[4]))
        perm = list(range(len(V))); rng.shuffle(perm)        # perm[old] = new
        NV = [None] * len(V)
        for old, new in enumerate(perm): NV[new] = V[old]
        NF = [[perm[i] for i in f] for f in F]; rng.shuffle(NF)
        save_obj(sys.argv[3], NV, NF)
        with open(sys.argv[3] + '.perm', 'w') as fh: fh.write('\n'.join(map(str, perm)) + '\n')


if __name__ == '__main__':
    main()
