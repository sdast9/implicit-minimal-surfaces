"""Topology Pre-Flight analyzer & Small-Defect Pre-Cleaner for Houdini surface meshes.

Computes (V, F, E, components, boundary loops b, genus g, non-manifold edges)
directly on hou.Geometry or NumPy (pts, faces), generates boundary loop polylines,
and provides optional automated small-defect pre-cleaning (detached island removal
+ fan-triangulation capping of small open boundary loops below a diameter threshold).
"""

from collections import defaultdict, deque
import numpy as np
try:
    import hou
except ImportError:
    hou = None


def analyze_mesh_topology_np(pts, faces):
    """Pure-NumPy surface topology analyzer returning (V, F, E, comp, b, g, loops)."""
    V = np.asarray(pts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int32)
    if len(V) == 0 or len(F) == 0:
        return {
            "V": 0, "F": 0, "E": 0, "components": 0,
            "boundary_loops": 0, "genus": 0, "non_manifold_edges": 0,
            "loop_vertex_lists": [], "loop_diameters": [],
        }

    edge_counts = defaultdict(int)
    adj = defaultdict(set)
    used_verts = set()
    n_faces = len(F)

    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        used_verts.add(a)
        used_verts.add(b)
        used_verts.add(c)
        for u, v in ((a, b), (b, c), (c, a)):
            adj[u].add(v)
            adj[v].add(u)
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1

    n_v = len(used_verts)
    n_e = len(edge_counts)

    visited = set()
    n_comp = 0
    for v in used_verts:
        if v in visited:
            continue
        n_comp += 1
        q = deque([v])
        visited.add(v)
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in visited:
                    visited.add(w)
                    q.append(w)

    # Directed boundary half-edges to preserve consistent orientation when capping holes
    dir_edges = set()
    for tri in F:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        dir_edges.add((a, b))
        dir_edges.add((b, c))
        dir_edges.add((c, a))

    bnd_next = defaultdict(list)
    bnd_adj = defaultdict(list)
    n_non_manifold = 0
    for (u, v), cnt in edge_counts.items():
        if cnt == 1:
            bnd_adj[u].append(v)
            bnd_adj[v].append(u)
            if (u, v) in dir_edges:
                bnd_next[u].append(v)
            else:
                bnd_next[v].append(u)
        elif cnt > 2:
            n_non_manifold += 1

    bnd_visited = set()
    loops = []
    loop_diams = []
    for start in bnd_adj:
        if start in bnd_visited:
            continue
        loop = [start]
        bnd_visited.add(start)
        cur = start
        while True:
            nxt = None
            for cand in bnd_next.get(cur, []):
                if cand not in bnd_visited:
                    nxt = cand
                    break
            if nxt is None:
                for cand in bnd_adj[cur]:
                    if cand not in bnd_visited:
                        nxt = cand
                        break
            if nxt is None:
                break
            loop.append(nxt)
            bnd_visited.add(nxt)
            cur = nxt
        loops.append(loop)
        lpts = V[np.asarray(loop, dtype=np.int32)]
        diam = float(np.linalg.norm(lpts.max(axis=0) - lpts.min(axis=0))) if len(lpts) >= 2 else 0.0
        loop_diams.append(diam)

    n_b = len(loops)
    chi = n_v - n_e + n_faces
    genus_num = 2 * n_comp - n_b - chi
    genus = genus_num // 2 if (genus_num % 2 == 0 and n_non_manifold == 0) else -1

    return {
        "V": n_v,
        "F": n_faces,
        "E": n_e,
        "components": n_comp,
        "boundary_loops": n_b,
        "genus": genus,
        "non_manifold_edges": n_non_manifold,
        "loop_vertex_lists": loops,
        "loop_diameters": loop_diams,
    }


def clean_mesh_small_defects_np(pts, faces, drop_islands=True, max_hole_diam=0.0):
    """Drop detached floating islands and cap open boundary loops smaller than max_hole_diam.

    Returns dict with:
      points (V', 3), faces (F', 3), before (stats), after (stats),
      islands_removed (int), holes_capped (int)
    """
    V = np.asarray(pts, dtype=np.float64).copy()
    F = np.asarray(faces, dtype=np.int32).copy()
    before = analyze_mesh_topology_np(V, F)

    islands_removed = 0
    if drop_islands and before["components"] > 1 and len(F) > 0:
        # Group faces by vertex connected components
        adj = defaultdict(set)
        for tri in F:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))
        visited = set()
        comps = []
        for v in adj:
            if v in visited:
                continue
            comp = set()
            q = deque([v])
            visited.add(v)
            while q:
                u = q.popleft()
                comp.add(u)
                for w in adj[u]:
                    if w not in visited:
                        visited.add(w)
                        q.append(w)
            comps.append(comp)
        if len(comps) > 1:
            largest = max(comps, key=len)
            islands_removed = len(comps) - 1
            keep_f = [tri for tri in F if int(tri[0]) in largest]
            F = np.asarray(keep_f, dtype=np.int32)
            # Compact vertex array
            used = sorted(largest)
            remap = {old: new for new, old in enumerate(used)}
            V = V[np.asarray(used, dtype=np.int32)]
            F = np.asarray([[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in F], dtype=np.int32)

    holes_capped = 0
    if max_hole_diam and float(max_hole_diam) > 0.0 and len(F) > 0:
        mid_stats = analyze_mesh_topology_np(V, F)
        new_pts = list(V)
        new_tris = list(F)
        for loop, diam in zip(mid_stats["loop_vertex_lists"], mid_stats["loop_diameters"]):
            if len(loop) < 3 or diam > float(max_hole_diam):
                continue
            lpts = V[np.asarray(loop, dtype=np.int32)]
            centroid = lpts.mean(axis=0)
            c_idx = len(new_pts)
            new_pts.append(centroid)
            m = len(loop)
            # Reverse boundary direction so cap triangles match outward winding
            for k in range(m):
                v_cur = int(loop[k])
                v_nxt = int(loop[(k + 1) % m])
                new_tris.append((v_nxt, v_cur, c_idx))
            holes_capped += 1
        if holes_capped > 0:
            V = np.asarray(new_pts, dtype=np.float64)
            F = np.asarray(new_tris, dtype=np.int32)

    after = analyze_mesh_topology_np(V, F)
    return {
        "points": V,
        "faces": F,
        "before": before,
        "after": after,
        "islands_removed": islands_removed,
        "holes_capped": holes_capped,
    }


def analyze_geometry_topology(geo):
    """Compute surface topology metrics on a hou.Geometry."""
    n_pts = len(geo.points())
    if n_pts == 0:
        return {
            "V": 0, "F": 0, "E": 0, "components": 0,
            "boundary_loops": 0, "genus": 0, "non_manifold_edges": 0,
            "loop_vertex_lists": [], "loop_diameters": [],
        }

    pts = np.frombuffer(
        geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3).astype(np.float64)
    tris = []
    for prim in geo.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        m = len(verts)
        if m < 3:
            continue
        idxs = [v.point().number() for v in verts]
        for k in range(1, m - 1):
            tris.append((idxs[0], idxs[k], idxs[k + 1]))
    F = np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)
    return analyze_mesh_topology_np(pts, F)


def format_topology_line(label, stats):
    g_str = str(stats["genus"]) if stats["genus"] >= 0 else "N/A (non-manifold)"
    line = (
        f"{label}: V={stats['V']}, F={stats['F']}, "
        f"comp={stats['components']}, g={g_str}, b={stats['boundary_loops']}"
    )
    if stats["non_manifold_edges"] > 0:
        line += f" [non-manifold edges: {stats['non_manifold_edges']}]"
    return line


def add_boundary_loops_overlay(out_geo, src_geo, loops, color=(1.0, 0.2, 0.1)):
    """Append open polylines for boundary loops to out_geo with bright Cd."""
    if not loops:
        return
    if out_geo.findPointAttrib("Cd") is None:
        out_geo.addAttrib(hou.attribType.Point, "Cd", (0.75, 0.75, 0.75))
    for loop in loops:
        if len(loop) < 2:
            continue
        poly = out_geo.createPolygon(is_closed=True)
        for vi in loop:
            pos = src_geo.point(int(vi)).position()
            pt = out_geo.createPoint()
            pt.setPosition(pos)
            pt.setAttribValue("Cd", color)
            poly.addVertex(pt)
