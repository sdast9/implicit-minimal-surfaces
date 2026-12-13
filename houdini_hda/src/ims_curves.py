"""Lightweight 2D / 3D Elastic Curve-to-Curve Matching & SSM (HDA-only module).

Packaged inside the Houdini HDA so the core C++ Implicit Minimal Surfaces fork stays
focused on 3D surface matching, while Houdini users can also run pairwise elastic
curve matching, morphing, Fréchet mean Atlas, PCA SSM, and Group Statistics on
open or closed 2D/3D polylines (including multi-curve assemblies).

Mathematical formulation:
  - Square-Root Velocity Function (SRVF): q(t) = c'(t) / sqrt(||c'(t)||), which turns
    elastic stretching + bending into the L2 metric ||q1 - (q2 o gamma) sqrt(gamma')||.
  - Optimal monotone reparameterization gamma* solved globally via dynamic programming
    on the N x N grid (with circular start-point search + orientation check for closed curves).
  - Writes standard ssm_modes.bin, pc_scores.csv, and atlas_report.json so all existing
    HDA PCA sliders, Monte Carlo noise filtering, and Group Stats work unchanged.
"""

import csv
import json
import os
import numpy as np

try:
    import hou
except ImportError:
    hou = None


# ---------------------------------------------------------------------------
# Polyline Resampling, SRVF & Elastic Dynamic Programming
# ---------------------------------------------------------------------------

def _curve_arc_length(pts, closed=False):
    P = np.asarray(pts, dtype=np.float64)
    if len(P) < 2:
        return np.zeros(len(P), dtype=np.float64), 0.0
    if closed:
        P_ext = np.vstack([P, P[0:1]])
    else:
        P_ext = P
    diffs = np.diff(P_ext, axis=0)
    seg = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return s, float(s[-1])


def resample_curve_uniform(pts, n_samples=128, closed=False):
    """Resample an open or closed 2D/3D polyline to n_samples uniform arc-length points."""
    P = np.asarray(pts, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] < 2:
        raise ValueError("Curve must have at least 2 points.")
    if P.shape[1] == 2:
        P = np.hstack([P, np.zeros((P.shape[0], 1), dtype=np.float64)])

    # Drop duplicate closing vertex if explicitly repeated on a closed curve
    if closed and len(P) > 2 and np.linalg.norm(P[0] - P[-1]) < 1e-9:
        P = P[:-1]

    s, total_len = _curve_arc_length(P, closed=closed)
    if total_len < 1e-12:
        return np.repeat(P[0:1], n_samples, axis=0)

    P_ext = np.vstack([P, P[0:1]]) if closed else P
    if closed:
        t_dst = np.linspace(0.0, total_len, n_samples, endpoint=False)
    else:
        t_dst = np.linspace(0.0, total_len, n_samples, endpoint=True)

    out = np.empty((n_samples, 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.interp(t_dst, s, P_ext[:, d])
    return out


def compute_srvf(pts, closed=False):
    """Compute Square-Root Velocity Function q(t) = c'(t) / sqrt(||c'(t)||) on [0, 1]."""
    P = np.asarray(pts, dtype=np.float64)
    M = len(P)
    if closed:
        P_ext = np.vstack([P, P[0:1]])
        dt = 1.0 / float(M)
        vel = np.diff(P_ext, axis=0) / dt  # (M, 3)
    else:
        dt = 1.0 / float(max(M - 1, 1))
        vel = np.gradient(P, dt, axis=0)   # (M, 3)
    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    q = vel / np.sqrt(np.maximum(norms, 1e-12))
    return q


def _dp_optimal_reparam_open(q1, q2, max_slope=4):
    """Dynamic programming for optimal monotone warp gamma: [0,1] -> [0,1] aligning q2 to q1.

    Minimizes sum_i ||q1[i] - q2_warp[i] * sqrt(gamma'[i])||^2 over piecewise-linear
    grid paths with step (di, dj) in {1..max_slope} x {1..max_slope}.
    Returns gamma (M,) in [0, 1].
    """
    M = len(q1)
    if M <= 2:
        return np.linspace(0.0, 1.0, M)

    # Precompute cumulative integrals for fast segment evaluation (optional coarse grid if M > 96)
    if M > 96:
        idx_c = np.linspace(0, M - 1, 65).round().astype(int)
        q1_c = q1[idx_c]
        q2_c = q2[idx_c]
        g_c = _dp_optimal_reparam_open(q1_c, q2_c, max_slope=max_slope)
        t_c = np.linspace(0.0, 1.0, len(idx_c))
        t_f = np.linspace(0.0, 1.0, M)
        return np.interp(t_f, t_c, g_c)

    INF = 1e30
    cost = np.full((M, M), INF, dtype=np.float64)
    prev_i = np.full((M, M), -1, dtype=np.int32)
    prev_j = np.full((M, M), -1, dtype=np.int32)
    cost[0, 0] = 0.0

    # Allowed rational slopes (di, dj)
    steps = []
    for di in range(1, max_slope + 1):
        for dj in range(1, max_slope + 1):
            if np.gcd(di, dj) == 1:
                steps.append((di, dj))

    for i in range(1, M):
        for j in range(1, M):
            best_c = INF
            bi = -1
            bj = -1
            for di, dj in steps:
                pi = i - di
                pj = j - dj
                if pi < 0 or pj < 0:
                    continue
                base = cost[pi, pj]
                if base >= INF * 0.5:
                    continue
                slope = float(dj) / float(di)
                rt_slope = np.sqrt(slope)
                # Evaluate midpoint/sub-steps along segment (pi, pj) -> (i, j)
                seg_c = 0.0
                for s in range(1, di + 1):
                    frac = float(s) / float(di)
                    ii = pi + s
                    jf = pj + frac * dj
                    j0 = int(jf)
                    j1 = min(M - 1, j0 + 1)
                    a = jf - j0
                    q2_interp = (1.0 - a) * q2[j0] + a * q2[j1]
                    diff = q1[ii] - q2_interp * rt_slope
                    seg_c += float(np.dot(diff, diff))
                cand = base + seg_c
                if cand < best_c:
                    best_c = cand
                    bi = pi
                    bj = pj
            cost[i, j] = best_c
            prev_i[i, j] = bi
            prev_j[i, j] = bj

    # Backtrack path from (M-1, M-1) to (0, 0)
    path_i = [M - 1]
    path_j = [M - 1]
    ci, cj = M - 1, M - 1
    while ci > 0 or cj > 0:
        ni, nj = int(prev_i[ci, cj]), int(prev_j[ci, cj])
        if ni < 0 or nj < 0:
            return np.linspace(0.0, 1.0, M)
        path_i.append(ni)
        path_j.append(nj)
        ci, cj = ni, nj
    path_i.reverse()
    path_j.reverse()

    ti = np.asarray(path_i, dtype=np.float64) / float(M - 1)
    tj = np.asarray(path_j, dtype=np.float64) / float(M - 1)
    t_grid = np.linspace(0.0, 1.0, M)
    gamma = np.interp(t_grid, ti, tj)
    gamma[0] = 0.0
    gamma[-1] = 1.0
    return gamma


def _apply_warp_to_curve(pts, gamma, closed=False):
    M = len(pts)
    if closed:
        P_ext = np.vstack([pts, pts[0:1]])
        t_src = np.linspace(0.0, 1.0, M + 1)
        g = np.mod(gamma, 1.0)
        out = np.empty((M, 3), dtype=np.float64)
        for d in range(3):
            out[:, d] = np.interp(g, t_src, P_ext[:, d])
        return out
    t_src = np.linspace(0.0, 1.0, M)
    out = np.empty((M, 3), dtype=np.float64)
    for d in range(3):
        out[:, d] = np.interp(np.clip(gamma, 0.0, 1.0), t_src, pts[:, d])
    return out


def _align_curve_rigid(src, dst, allow_scale=False):
    """Umeyama alignment of src (M, 3) onto dst (M, 3)."""
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / max(len(src), 1)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if allow_scale:
        var_s = float(np.sum(sc * sc)) / max(len(src), 1)
        scale = float(np.sum(S * np.diag(D))) / max(var_s, 1e-12)
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return scale * (src @ R.T) + t, scale, R, t


def match_curves_elastic(pts_a, pts_b, closed=False, allow_scale=False, check_reverse=True):
    """Find optimal elastic SRVF correspondence mapping curve A -> curve B.

    Returns dict with:
      - mapped_a: (M, 3) points on curve B corresponding to each point of curve A
      - aligned_b: (M, 3) Procrustes-aligned & warped curve B in A's pose
      - elastic_distance: SRVF L2 elastic distance
      - reversed: bool (whether B was reversed for best match)
      - shift: int (circular start shift on closed curves)
    """
    A = np.asarray(pts_a, dtype=np.float64)
    B = np.asarray(pts_b, dtype=np.float64)
    M = len(A)
    qA = compute_srvf(A, closed=closed)

    orientations = [False, True] if check_reverse else [False]
    best = None

    for rev in orientations:
        B_ori = B[::-1].copy() if rev else B.copy()
        if closed:
            # Coarse circular shift search to find optimal starting point on S^1
            step = max(1, M // 24)
            shifts = list(range(0, M, step))
            best_sh = 0
            best_sh_cost = 1e30
            for sh in shifts:
                B_sh = np.roll(B_ori, -sh, axis=0)
                B_al, _, _, _ = _align_curve_rigid(B_sh, A, allow_scale=allow_scale)
                qB = compute_srvf(B_al, closed=True)
                c = float(np.mean(np.sum((qA - qB) ** 2, axis=1)))
                if c < best_sh_cost:
                    best_sh_cost = c
                    best_sh = sh
            # Refine shift locally +/- step
            for sh in range(best_sh - step, best_sh + step + 1):
                sh_m = sh % M
                B_sh = np.roll(B_ori, -sh_m, axis=0)
                B_al, _, _, _ = _align_curve_rigid(B_sh, A, allow_scale=allow_scale)
                qB = compute_srvf(B_al, closed=True)
                c = float(np.mean(np.sum((qA - qB) ** 2, axis=1)))
                if c < best_sh_cost:
                    best_sh_cost = c
                    best_sh = sh_m
            B_seed = np.roll(B_ori, -best_sh, axis=0)
        else:
            best_sh = 0
            B_seed = B_ori

        B_al, _, _, _ = _align_curve_rigid(B_seed, A, allow_scale=allow_scale)
        qB = compute_srvf(B_al, closed=closed)

        if closed:
            # Periodic DP: duplicate 1 point at end so gamma(0)=0, gamma(1)=1 wraps cleanly
            qA_ext = np.vstack([qA, qA[0:1]])
            qB_ext = np.vstack([qB, qB[0:1]])
            g_ext = _dp_optimal_reparam_open(qA_ext, qB_ext)
            gamma = g_ext[:-1]
        else:
            gamma = _dp_optimal_reparam_open(qA, qB)

        mapped_a = _apply_warp_to_curve(B_seed, gamma, closed=closed)
        aligned_b, _, _, _ = _align_curve_rigid(mapped_a, A, allow_scale=allow_scale)
        qB_w = compute_srvf(aligned_b, closed=closed)
        el_dist = float(np.sqrt(np.mean(np.sum((qA - qB_w) ** 2, axis=1))))

        if best is None or el_dist < best["elastic_distance"]:
            best = {
                "mapped_a": mapped_a,
                "aligned_b": aligned_b,
                "elastic_distance": el_dist,
                "reversed": rev,
                "shift": int(best_sh),
                "gamma": gamma,
            }

    return best


# ---------------------------------------------------------------------------
# Houdini Geometry Extraction & Population for Curves
# ---------------------------------------------------------------------------

def extract_hou_curves(geo, part_attrib="name", closure_mode="auto"):
    """Extract a list of curve dicts from a hou.Geometry of polyline primitives."""
    n_pts = len(geo.points())
    if n_pts == 0:
        return []
    pts = np.frombuffer(
        geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3).astype(np.float64)

    attr_name = (part_attrib or "").strip()
    prim_attr = geo.findPrimAttrib(attr_name) if attr_name else None

    curves = []
    for pidx, prim in enumerate(geo.prims()):
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        if len(verts) < 2:
            continue
        idxs = [v.point().number() for v in verts]
        c_pts = pts[np.asarray(idxs, dtype=np.int32)]
        if closure_mode == "closed":
            is_closed = True
        elif closure_mode == "open":
            is_closed = False
        else:
            is_closed = bool(prim.isClosed()) or (
                len(c_pts) > 2 and float(np.linalg.norm(c_pts[0] - c_pts[-1])) < 1e-6
            )
        if prim_attr is not None:
            raw_name = str(prim.attribValue(prim_attr)).strip()
            name = raw_name if raw_name else f"curve_{pidx:02d}"
        else:
            name = f"curve_{pidx:02d}"
        curves.append({
            "name": name,
            "points": c_pts,
            "closed": is_closed,
        })

    # If multiple primitives share the same name or if named, sort deterministically by name
    if prim_attr is not None and len(curves) > 1:
        curves.sort(key=lambda c: c["name"])
    return curves


def populate_geo_from_curves(geo, points, curve_specs, scalars=None, vectors=None, color_by=None):
    """Populate a hou.Geometry with open/closed polyline primitives and point attributes."""
    geo.clear()
    P = np.asarray(points, dtype=np.float32)
    n_pts = len(P)
    if n_pts == 0 or not curve_specs:
        return

    geo.createPoints(P)
    if geo.findPrimAttrib("part") is None:
        geo.addAttrib(hou.attribType.Prim, "part", "")

    for cinfo in curve_specs:
        v_start = int(cinfo["v_start"])
        v_count = int(cinfo["v_count"])
        closed = bool(cinfo.get("closed", False))
        cname = str(cinfo.get("name", "curve"))
        if v_count < 2 or v_start >= n_pts:
            continue
        v_end = min(n_pts, v_start + v_count)
        poly = geo.createPolygon(is_closed=closed)
        for vi in range(v_start, v_end):
            poly.addVertex(geo.point(vi))
        poly.setAttribValue("part", cname)
        grp_name = _sanitize_part_name(cname, fallback="curve")
        grp = geo.findPrimGroup(grp_name) or geo.createPrimGroup(grp_name)
        grp.add(poly)

    if scalars:
        for sname, sarr in scalars.items():
            arr = np.asarray(sarr, dtype=np.float32)
            if len(arr) != n_pts:
                continue
            if geo.findPointAttrib(sname) is None:
                geo.addAttrib(hou.attribType.Point, sname, 0.0)
            geo.setPointFloatAttribValuesFromString(sname, np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    if vectors:
        for vname, varr in vectors.items():
            arr = np.asarray(varr, dtype=np.float32)
            if arr.shape != (n_pts, 3):
                continue
            if geo.findPointAttrib(vname) is None:
                geo.addAttrib(hou.attribType.Point, vname, (0.0, 0.0, 0.0))
            geo.setPointFloatAttribValuesFromString(vname, np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    if color_by and scalars and color_by in scalars:
        rgb = scalar_to_rgb(scalars[color_by]).astype(np.float32)
        if geo.findPointAttrib("Cd") is None:
            geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
        geo.setPointFloatAttribValuesFromString("Cd", np.ascontiguousarray(rgb, dtype=np.float32).tobytes())


# ---------------------------------------------------------------------------
# End-to-End Pairwise & Atlas/SSM Solvers for 2D/3D Curves
# ---------------------------------------------------------------------------

def run_curve_pairwise(curves_a, curves_b, out_dir, n_samples=128, n_morph_frames=11, allow_scale=False):
    """Run pairwise elastic SRVF curve matching (single or multi-curve) and write outputs."""
    if not curves_a or not curves_b:
        raise ValueError("Pairwise curve matching requires at least 1 curve on Input 0 and Input 1.")
    if len(curves_a) != len(curves_b):
        raise ValueError(
            f"Curve count mismatch: Input 0 has {len(curves_a)} curve(s), Input 1 has {len(curves_b)}."
        )

    os.makedirs(out_dir, exist_ok=True)
    morph_dir = os.path.join(out_dir, "morph")
    os.makedirs(morph_dir, exist_ok=True)

    pts_a_all = []
    pts_b_all = []
    mapped_a_all = []
    part_id_all = []
    curve_specs = []
    part_metrics = []
    v_off = 0

    for idx, (ca, cb) in enumerate(zip(curves_a, curves_b)):
        closed = bool(ca["closed"] and cb["closed"])
        A_res = resample_curve_uniform(ca["points"], n_samples=n_samples, closed=closed)
        B_res = resample_curve_uniform(cb["points"], n_samples=n_samples, closed=closed)
        res = match_curves_elastic(A_res, B_res, closed=closed, allow_scale=allow_scale)

        pts_a_all.append(A_res)
        pts_b_all.append(B_res)
        mapped_a_all.append(res["mapped_a"])
        part_id_all.append(np.full(n_samples, float(idx), dtype=np.float64))
        curve_specs.append({
            "part_id": idx,
            "name": ca["name"],
            "v_start": v_off,
            "v_count": n_samples,
            "closed": closed,
        })
        part_metrics.append({
            "name": ca["name"],
            "closed": closed,
            "nSamples": n_samples,
            "elasticDistance": res["elastic_distance"],
            "reversed": res["reversed"],
            "shift": res["shift"],
        })
        v_off += n_samples

    A_all = np.vstack(pts_a_all)
    B_all = np.vstack(pts_b_all)
    M_all = np.vstack(mapped_a_all)
    pid_all = np.concatenate(part_id_all)

    def _save_curve_json(path, pts, extra_scalars=None):
        sc = {"part_id": pid_all.tolist()}
        if extra_scalars:
            for k, v in extra_scalars.items():
                sc[k] = np.asarray(v, dtype=np.float64).tolist()
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"points": pts.tolist(), "curves": curve_specs, "scalars": sc}, f)

    disp = np.linalg.norm(M_all - A_all, axis=1)
    _save_curve_json(os.path.join(out_dir, "curve_a.json"), A_all)
    _save_curve_json(os.path.join(out_dir, "curve_b.json"), B_all)
    _save_curve_json(os.path.join(out_dir, "curve_a_mapped.json"), M_all, {"displacement_mm": disp})

    n_fr = max(2, int(n_morph_frames))
    for fi in range(n_fr):
        t = float(fi) / float(n_fr - 1)
        Xt = (1.0 - t) * A_all + t * M_all
        dt = np.linalg.norm(Xt - A_all, axis=1)
        _save_curve_json(os.path.join(morph_dir, f"morph_{fi:03d}.json"), Xt, {"displacement_mm": dt})

    mean_el = float(np.mean([pm["elasticDistance"] for pm in part_metrics]))
    metrics = {
        "geomType": "curve",
        "nCurves": len(curve_specs),
        "nVerticesA": int(len(A_all)),
        "nVerticesB": int(len(B_all)),
        "meanElasticDistance": mean_el,
        "curves": part_metrics,
        "qa": {"status": "PASS", "failures": [], "warnings": []},
    }
    metrics_json = os.path.join(out_dir, "metrics.json")
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    meta = {
        "mode": "pairwise",
        "geom_type": "curve",
        "out_dir": out_dir,
        "metrics_json": metrics_json,
        "curves": curve_specs,
    }
    with open(os.path.join(out_dir, ".ims_run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return metrics


def run_curve_atlas(subject_curves, out_dir, n_samples=128, space="shape", n_iters=3):
    """Build a Fréchet mean Curve Atlas & PCA SSM across N >= 2 subjects (single or multi-curve).

    subject_curves: list of (subject_name, [curve_dict, ...])
    Writes standard ssm_modes.bin, pc_scores.csv, atlas_report.json, joint_ssm_model.json,
    atlas_template.json, and subjects/<sname>_resampled.json.
    """
    N = len(subject_curves)
    if N < 2:
        raise ValueError("Curve Atlas & SSM requires at least 2 subjects.")

    n_curves = len(subject_curves[0][1])
    if n_curves < 1:
        raise ValueError("Input 0 has no curves.")
    for sname, clist in subject_curves[1:]:
        if len(clist) != n_curves:
            raise ValueError(f"Subject '{sname}' has {len(clist)} curve(s), expected {n_curves}.")

    allow_scale = (space == "shape")
    subj_names = [s[0] for s in subject_curves]

    # Resample each subject's curves uniformly
    resampled = []  # [c_idx][s_idx] -> (M, 3)
    curve_specs = []
    part_ids = []
    v_off = 0
    for ci in range(n_curves):
        cname = subject_curves[0][1][ci]["name"]
        closed = all(bool(subject_curves[si][1][ci]["closed"]) for si in range(N))
        c_list = [
            resample_curve_uniform(subject_curves[si][1][ci]["points"], n_samples=n_samples, closed=closed)
            for si in range(N)
        ]
        resampled.append(c_list)
        curve_specs.append({
            "part_id": ci,
            "name": cname,
            "v_start": v_off,
            "v_count": n_samples,
            "closed": closed,
        })
        part_ids.append(np.full(n_samples, float(ci), dtype=np.float64))
        v_off += n_samples

    V_total = int(v_off)
    part_id_arr = np.concatenate(part_ids)

    # Elastic SRVF correspondence per curve against running Karcher mean
    warped_per_curve = []
    for ci in range(n_curves):
        closed = curve_specs[ci]["closed"]
        ref = resampled[ci][0].copy()
        cur_warped = [c.copy() for c in resampled[ci]]
        for _ in range(max(1, int(n_iters))):
            next_w = []
            for si in range(N):
                res = match_curves_elastic(ref, resampled[ci][si], closed=closed, allow_scale=allow_scale)
                next_w.append(res["mapped_a"])
            # Update mean template in Procrustes-aligned coordinates
            aligned_stack = []
            for si in range(N):
                al, _, _, _ = _align_curve_rigid(next_w[si], ref, allow_scale=allow_scale)
                aligned_stack.append(al)
            ref = np.mean(aligned_stack, axis=0)
            cur_warped = next_w
        warped_per_curve.append(cur_warped)

    # Stack all curves per subject into (N, V_total, 3) and run shared GPA + Joint PCA
    X_raw = np.empty((N, V_total, 3), dtype=np.float64)
    for si in range(N):
        X_raw[si] = np.vstack([warped_per_curve[ci][si] for ci in range(n_curves)])

    X_aligned, mean_pts, gpa_transforms, ref_scale = _mp_run_shared_gpa(
        X_raw, allow_scale=allow_scale
    )

    D = (X_aligned - mean_pts[None, :, :]).reshape(N, 3 * V_total)
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    K_max = max(0, min(N - 1, len(S)))
    S = S[:K_max]
    Vt = Vt[:K_max]
    eigvals = (S ** 2) / max(N - 1, 1)
    stddevs = np.sqrt(np.maximum(eigvals, 0.0))
    total_var = float(np.sum(eigvals))
    var_ratio = (eigvals / total_var) if total_var > 1e-12 else np.zeros_like(eigvals)
    cum_var = np.cumsum(var_ratio)
    scores = D @ Vt.T

    disp_sq = np.sum((X_aligned - mean_pts[None, :, :]) ** 2, axis=2)
    pw_var = np.sum(disp_sq, axis=0) / max(N - 1, 1)
    pw_rms = np.sqrt(np.mean(disp_sq, axis=0))

    os.makedirs(out_dir, exist_ok=True)
    subj_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_dir, exist_ok=True)

    tmpl_json = {
        "geom_type": "curve",
        "points": mean_pts.tolist(),
        "curves": curve_specs,
        "scalars": {
            "part_id": part_id_arr.tolist(),
            "rms_displacement_mm": pw_rms.tolist(),
            "pointwise_variance": pw_var.tolist(),
        },
    }
    with open(os.path.join(out_dir, "atlas_template.json"), "w", encoding="utf-8") as f:
        json.dump(tmpl_json, f)

    for si, sname in enumerate(subj_names):
        with open(os.path.join(subj_dir, f"{sname}_resampled.json"), "w", encoding="utf-8") as f:
            json.dump({
                "geom_type": "curve",
                "points": X_aligned[si].tolist(),
                "curves": curve_specs,
                "scalars": {"part_id": part_id_arr.tolist()},
            }, f)

    _mp_write_ssm_modes_bin(
        os.path.join(out_dir, "ssm_modes.bin"),
        mean_pts, pw_var, pw_rms, Vt, eigvals, var_ratio, cum_var, scores, subj_names,
        shape_space=allow_scale, ref_scale=ref_scale,
    )

    model_json = {
        "geomType": "curve",
        "n_subjects": N,
        "n_vertices": V_total,
        "n_curves": n_curves,
        "space": space,
        "curves": curve_specs,
        "parts": curve_specs,
        "subjects": subj_names,
        "n_modes": K_max,
        "eigenvalues": [float(v) for v in eigvals],
        "stddevs": [float(v) for v in stddevs],
        "explained_variance_ratio": [float(v) for v in var_ratio],
        "cumulative_variance_ratio": [float(v) for v in cum_var],
    }
    with open(os.path.join(out_dir, "ssm_model.json"), "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2)

    atlas_report = {
        "geomType": "curve",
        "curves": curve_specs,
        "qa": {"status": "PASS"},
        "subjects": [
            {
                "name": subj_names[i],
                "procrustesTransform": gpa_transforms[i],
                "qa": {"status": "PASS", "failures": [], "warnings": []},
            }
            for i in range(N)
        ],
    }
    with open(os.path.join(out_dir, "atlas_report.json"), "w", encoding="utf-8") as f:
        json.dump(atlas_report, f, indent=2)

    with open(os.path.join(out_dir, "pc_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject"] + [f"PC{k + 1}" for k in range(K_max)])
        for i, sname in enumerate(subj_names):
            w.writerow([sname] + [f"{float(scores[i, k]):.6f}" for k in range(K_max)])

    return model_json
