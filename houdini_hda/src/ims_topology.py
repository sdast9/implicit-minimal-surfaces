"""Topology Pre-Flight analyzer for Houdini surface meshes.

Computes (V, F, E, components, boundary loops b, genus g, non-manifold edges)
directly on hou.Geometry using pure Python + NumPy, and can generate boundary
loop polylines for viewport visualization.
"""

from collections import defaultdict, deque
import numpy as np
import hou


def analyze_geometry_topology(geo):
    """Compute surface topology metrics on a hou.Geometry.

    Returns dict with V, F, E, components, boundary_loops, genus, non_manifold_edges,
    open_boundary_edges, and loop_vertex_lists.
    """
    n_pts = len(geo.points())
    if n_pts == 0:
        return {
            "V": 0, "F": 0, "E": 0, "components": 0,
            "boundary_loops": 0, "genus": 0, "non_manifold_edges": 0,
            "loop_vertex_lists": [],
        }

    edge_counts = defaultdict(int)
    adj = defaultdict(set)
    used_verts = set()
    n_faces = 0

    for prim in geo.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        m = len(verts)
        if m < 3:
            continue
        idxs = [v.point().number() for v in verts]
        # Treat n-gons as fan-triangulated for Euler characteristic consistency
        for k in range(1, m - 1):
            tri = (idxs[0], idxs[k], idxs[k + 1])
            n_faces += 1
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                used_verts.add(a)
                used_verts.add(b)
                adj[a].add(b)
                adj[b].add(a)
                key = (a, b) if a < b else (b, a)
                edge_counts[key] += 1

    n_v = len(used_verts)
    n_e = len(edge_counts)

    # Connected components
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

    # Boundary edges (count == 1) and non-manifold edges (count > 2)
    bnd_adj = defaultdict(list)
    n_non_manifold = 0
    for (a, b), cnt in edge_counts.items():
        if cnt == 1:
            bnd_adj[a].append(b)
            bnd_adj[b].append(a)
        elif cnt > 2:
            n_non_manifold += 1

    # Trace boundary loops
    bnd_visited = set()
    loops = []
    for start in bnd_adj:
        if start in bnd_visited:
            continue
        loop = [start]
        bnd_visited.add(start)
        cur = start
        while True:
            nxt = None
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

    n_b = len(loops)
    chi = n_v - n_e + n_faces
    # For orientable surface with c components and b boundary loops:
    # chi = 2*c - 2*g - b  =>  g = (2*c - b - chi) / 2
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
    }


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
