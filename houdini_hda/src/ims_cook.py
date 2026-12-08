"""PythonCook and real-time viewport synthesis for ImplicitMinimalSurfaces SOP HDA.

Handles:
- In-memory hou.session caching of parsed VTK/OBJ meshes and ssm_modes.bin
- Pairwise real-time Morph t (Linear NumPy interpolation or ARAP cached frames)
- Cohort Atlas & SSM real-time PCA Mode Explorer (Modes 1..6, +/-3 sigma)
  and Mean <-> Subject morphing
- Out-of-Sample Projection residual_mm heatmap + detail attribute stamping
- Viewport overlays for picked landmarks and boundary loops
"""

import glob
import json
import os
import numpy as np
import hou


def _cache():
    return hou.session.__dict__.setdefault("ims_hda_cache", {})


def _clear_node_cache(node):
    c = _cache()
    prefix = node.path() + "::"
    for k in [k for k in c if k.startswith(prefix)]:
        c.pop(k, None)


def _cached_mesh(node, key, path):
    if not path or not os.path.isfile(path):
        return None
    mtime = os.path.getmtime(path)
    full_key = f"{node.path()}::{key}"
    c = _cache()
    entry = c.get(full_key)
    if entry is not None and entry["path"] == path and entry["mtime"] == mtime:
        return entry["data"]
    data = read_surface_mesh(path)
    c[full_key] = {"path": path, "mtime": mtime, "data": data}
    return data


def _cached_ssm(node, atlas_dir):
    bin_path = os.path.join(atlas_dir, "ssm_modes.bin")
    if not os.path.isfile(bin_path):
        return None
    mtime = os.path.getmtime(bin_path)
    full_key = f"{node.path()}::ssm"
    c = _cache()
    entry = c.get(full_key)
    if entry is not None and entry["path"] == bin_path and entry["mtime"] == mtime:
        return entry["data"]
    data = load_ssm_model(atlas_dir)
    c[full_key] = {"path": bin_path, "mtime": mtime, "data": data}
    return data


def _procrustes_align_np(src, ref, allow_scale=False):
    """Exact Umeyama proper SO(3) rigid/similarity alignment src -> ref (N, 3)."""
    mu_s = src.mean(axis=0)
    mu_r = ref.mean(axis=0)
    sc = src - mu_s
    rc = ref - mu_r
    n = max(1, len(src))
    cov = (rc.T @ sc) / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0.0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if allow_scale:
        var_s = float(np.sum(sc * sc)) / n
        trace_ds = float(S[0] + S[1] + D[2, 2] * S[2])
        scale = (trace_ds / var_s) if (var_s > 1e-18 and trace_ds > 1e-18) else 1.0
    else:
        scale = 1.0
    t = mu_r - scale * (R @ mu_s)
    return scale * (src @ R.T) + t


def _append_landmark_overlay(geo, node, src_geo_a, src_geo_b, include_a=True, include_b=False):
    """Draw picked landmarks as colored polylines / marker crosses in viewport."""
    if not node.evalParm("show_landmarks"):
        return
    n = int(node.evalParm("num_landmarks"))
    if n <= 0:
        return
    if geo.findPointAttrib("Cd") is None:
        geo.addAttrib(hou.attribType.Point, "Cd", (0.75, 0.75, 0.75))

    n_a = len(src_geo_a.points()) if src_geo_a is not None else 0
    n_b = len(src_geo_b.points()) if src_geo_b is not None else 0

    for i in range(1, n + 1):
        idxs_a = parse_point_selection_string(node.evalParm(f"lm_a{i}"), n_a) if include_a else []
        idxs_b = parse_point_selection_string(node.evalParm(f"lm_b{i}"), n_b) if include_b else []

        # Draw curve polylines if >= 2 points
        for src_geo, idxs, col in (
            (src_geo_a, idxs_a, (1.0, 0.85, 0.1)),
            (src_geo_b, idxs_b, (0.1, 0.85, 1.0)),
        ):
            if not idxs or src_geo is None:
                continue
            if len(idxs) >= 2:
                poly = geo.createPolygon(is_closed=False)
                for vi in idxs:
                    pt = geo.createPoint()
                    pt.setPosition(src_geo.point(vi).position())
                    pt.setAttribValue("Cd", col)
                    poly.addVertex(pt)
            else:
                pt = geo.createPoint()
                pt.setPosition(src_geo.point(idxs[0]).position())
                pt.setAttribValue("Cd", col)

        # If showing both meshes, draw correspondence connector line
        if include_a and include_b and idxs_a and idxs_b and src_geo_a and src_geo_b:
            poly = geo.createPolygon(is_closed=False)
            p0 = geo.createPoint()
            p0.setPosition(src_geo_a.point(idxs_a[0]).position())
            p0.setAttribValue("Cd", (0.2, 1.0, 0.3))
            p1 = geo.createPoint()
            p1.setPosition(src_geo_b.point(idxs_b[0]).position())
            p1.setAttribValue("Cd", (0.2, 1.0, 0.3))
            poly.addVertex(p0)
            poly.addVertex(p1)


# ---------------------------------------------------------------------------
# Pairwise Cook
# ---------------------------------------------------------------------------

def _find_mapped_file(out_dir, stem):
    for ext in (".vtk", ".obj"):
        p = os.path.join(out_dir, f"{stem}_mapped{ext}")
        if os.path.isfile(p):
            return p
    return None


def _cook_pairwise(node, geo):
    view = node.parm("pairwise_view").evalAsString()
    color_mode = node.parm("pairwise_color").evalAsString()
    inputs = node.inputs()
    geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
    geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None

    if view == "input_a":
        if geo_a is not None:
            geo.clear()
            geo.merge(geo_a)
            if node.evalParm("show_boundary_loops"):
                stats = analyze_geometry_topology(geo_a)
                add_boundary_loops_overlay(geo, geo_a, stats["loop_vertex_lists"])
            _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=True, include_b=False)
        return True

    if view == "input_b":
        if geo_b is not None:
            geo.clear()
            geo.merge(geo_b)
            if node.evalParm("show_boundary_loops"):
                stats = analyze_geometry_topology(geo_b)
                add_boundary_loops_overlay(geo, geo_b, stats["loop_vertex_lists"])
            _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=False, include_b=True)
        return True

    if view == "both_inputs":
        geo.clear()
        if geo_a is not None:
            geo.merge(geo_a)
        if geo_b is not None:
            geo.merge(geo_b)
        _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=True, include_b=True)
        return True

    out_dir = _mode_output_dir(node, "pairwise")
    meta_path = os.path.join(out_dir, ".ims_run_meta.json")
    if not os.path.isfile(meta_path):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mapped_a_path = _find_mapped_file(out_dir, meta.get("stem_a", "mesh_a"))
    mapped_b_path = _find_mapped_file(out_dir, meta.get("stem_b", "mesh_b"))

    if view == "mapped_a":
        m = _cached_mesh(node, "mapped_a", mapped_a_path)
        if m is None:
            return False
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, m["points"], m["faces"], m["scalars"], m["vectors"], color_by=cb)
        return True

    if view == "mapped_b":
        m = _cached_mesh(node, "mapped_b", mapped_b_path)
        if m is None:
            return False
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, m["points"], m["faces"], m["scalars"], m["vectors"], color_by=cb)
        return True

    # Live Morph (view == "morph")
    morph_dir = os.path.join(out_dir, "morph")
    morph_frames = sorted(glob.glob(os.path.join(morph_dir, "morph_*.vtk")))
    n_frames = len(morph_frames) if len(morph_frames) >= 2 else max(2, int(node.evalParm("morph_frames")))

    driver_parm = node.parm("morph_driver")
    use_timeline = (driver_parm is not None and driver_parm.evalAsString() == "timeline")
    if use_timeline:
        start_f = float(node.evalParm("morph_start_frame")) if node.parm("morph_start_frame") else 1.0
        cur_f = float(hou.frame())
        t = float(np.clip((cur_f - start_f) / max(1.0, float(n_frames - 1)), 0.0, 1.0))
    else:
        t = float(np.clip(node.evalParm("morph_t"), 0.0, 1.0))

    morph_mode = node.parm("morph_mode").evalAsString()

    # If ARAP morph frames exist on disk, load/interpolate between adjacent ARAP frames!
    if morph_mode == "arap" and len(morph_frames) >= 2:
        idx_f = t * (len(morph_frames) - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(i0 + 1, len(morph_frames) - 1)
        frac = idx_f - i0
        m0 = _cached_mesh(node, f"morph_{i0}", morph_frames[i0])
        if i1 == i0 or frac < 1e-6:
            pts = m0["points"]
            scalars = dict(m0["scalars"])
            vectors = dict(m0["vectors"])
        else:
            m1 = _cached_mesh(node, f"morph_{i1}", morph_frames[i1])
            pts = (1.0 - frac) * m0["points"] + frac * m1["points"]
            scalars = {}
            for k in m0["scalars"]:
                if k in m1["scalars"]:
                    scalars[k] = (1.0 - frac) * m0["scalars"][k] + frac * m1["scalars"][k]
            vectors = {}
            for k in m0["vectors"]:
                if k in m1["vectors"]:
                    vectors[k] = (1.0 - frac) * m0["vectors"][k] + frac * m1["vectors"][k]
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, pts, m0["faces"], scalars, vectors, color_by=cb)
        return True

    # Instant Linear Morph between original Mesh A and Mapped A (-> B)
    orig_a = _cached_mesh(node, "orig_a", meta.get("path_a", ""))
    map_a = _cached_mesh(node, "mapped_a", mapped_a_path)
    if orig_a is None or map_a is None or len(orig_a["points"]) != len(map_a["points"]):
        if map_a is not None:
            populate_geo_from_mesh(geo, map_a["points"], map_a["faces"], map_a["scalars"], map_a["vectors"])
            return True
        return False

    X0 = orig_a["points"]
    X1 = map_a["points"]
    if node.evalParm("morph_procrustes"):
        X1 = _procrustes_align_np(X1, X0, allow_scale=bool(node.evalParm("morph_align_scale")))

    Xt = (1.0 - t) * X0 + t * X1
    disp_vec = Xt - X0
    disp_mag = np.linalg.norm(disp_vec, axis=1)

    scalars = dict(map_a["scalars"])
    scalars["displacement_mm"] = disp_mag
    vectors = dict(map_a["vectors"])
    vectors["displacement_vec"] = disp_vec

    cb = color_mode if color_mode != "none" else None
    populate_geo_from_mesh(geo, Xt, map_a["faces"], scalars, vectors, color_by=cb)
    return True


# ---------------------------------------------------------------------------
# Cohort Atlas & SSM Cook
# ---------------------------------------------------------------------------

def _cached_json(node, key, path):
    if not path or not os.path.isfile(path):
        return None
    mtime = os.path.getmtime(path)
    full_key = f"{node.path()}::json::{key}"
    c = _cache()
    entry = c.get(full_key)
    if entry is not None and entry["path"] == path and entry["mtime"] == mtime:
        return entry["data"]
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    c[full_key] = {"path": path, "mtime": mtime, "data": data}
    return data


def _nearest_vertex_dist_mm(pts_src, pts_dst):
    """Fast Euclidean nearest-vertex distance from each point in pts_src (N,3) to pts_dst (M,3)."""
    a = np.asarray(pts_src, dtype=np.float64)
    b = np.asarray(pts_dst, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a),), dtype=np.float64)
    try:
        from scipy.spatial import cKDTree
        dists, _ = cKDTree(b).query(a, k=1)
        return np.asarray(dists, dtype=np.float64)
    except Exception:
        pass
    b_sq = np.sum(b * b, axis=1)[None, :]
    out = np.empty((len(a),), dtype=np.float64)
    chunk = 512
    for s in range(0, len(a), chunk):
        e = min(len(a), s + chunk)
        ac = a[s:e]
        a_sq = np.sum(ac * ac, axis=1)[:, None]
        d2 = np.maximum(0.0, a_sq + b_sq - 2.0 * (ac @ b.T))
        out[s:e] = np.sqrt(np.min(d2, axis=1))
    return out


def _template_corr_rgb(tmpl_pts):
    """Map normalized 3D coordinates on the undeformed Atlas Template to smooth RGB [0.15, 0.95]."""
    p = np.asarray(tmpl_pts, dtype=np.float64)
    if len(p) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    norm = np.clip((p - lo) / span, 0.0, 1.0)
    return np.ascontiguousarray(0.15 + 0.80 * norm, dtype=np.float32)


def _apply_procrustes_dict(pts, xf):
    """Apply exact GPA ProcrustesTransform {scale, rotation(9), translation(3)} to (N,3) points."""
    p = np.asarray(pts, dtype=np.float64)
    if not isinstance(xf, dict):
        return p
    rot = xf.get("rotation")
    trans = xf.get("translation")
    scale = float(xf.get("scale", 1.0))
    if not rot or len(rot) != 9 or not trans or len(trans) != 3:
        return p
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    t = np.asarray(trans, dtype=np.float64).reshape(1, 3)
    return scale * (p @ R.T) + t


def _mesh_from_hou_geo(src_geo):
    """Extract (points, faces) dict directly from a wired Houdini hou.Geometry."""
    if src_geo is None:
        return None
    n_pts = len(src_geo.points())
    if n_pts == 0:
        return None
    pts = np.frombuffer(
        src_geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3).astype(np.float64).copy()
    faces = []
    for prim in src_geo.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        if len(verts) < 3:
            continue
        idxs = [v.point().number() for v in verts]
        if len(idxs) == 3:
            faces.append(idxs)
        else:
            p0 = idxs[0]
            for k in range(1, len(idxs) - 1):
                faces.append([p0, idxs[k], idxs[k + 1]])
    return {
        "points": pts,
        "faces": np.asarray(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32),
        "scalars": {},
        "vectors": {},
    }


def _find_original_subject_mesh(node, atlas_dir, subj_name, subj_idx):
    """Locate and load the original un-resampled subject mesh for Correspondence QA."""
    src_json = _cached_json(node, "cohort_sources", os.path.join(atlas_dir, "cohort_subject_sources.json"))
    cand_paths = []
    if isinstance(src_json, dict):
        by_name = src_json.get("by_name", {})
        if subj_name in by_name:
            cand_paths.append(by_name[subj_name])
        ordered = src_json.get("ordered", [])
        if 0 <= subj_idx < len(ordered) and isinstance(ordered[subj_idx], dict):
            p = ordered[subj_idx].get("path")
            if p:
                cand_paths.append(p)

    parent_dir = os.path.dirname(os.path.abspath(atlas_dir))
    for base_dir in (os.path.join(parent_dir, "cohort_inputs"), os.path.join(_work_dir(node), "cohort_inputs")):
        for ext in (".obj", ".vtk"):
            cand_paths.append(os.path.join(base_dir, f"{subj_name}{ext}"))

    cpath = node.evalParm("cohort_path").strip()
    if cpath:
        cpath = os.path.abspath(os.path.expanduser(cpath))
        if os.path.isdir(cpath):
            for ext in (".vtk", ".obj"):
                cand_paths.append(os.path.join(cpath, f"{subj_name}{ext}"))

    for p in cand_paths:
        if p and os.path.isfile(p) and os.path.splitext(p)[1].lower() in (".vtk", ".obj"):
            try:
                m = _cached_mesh(node, f"orig_subj_{subj_idx}", p)
                if m is not None and len(m["points"]) > 0:
                    return m
            except Exception:
                continue

    if node.parm("cohort_source").evalAsString() == "inputs":
        inputs = [inp for inp in node.inputs() if inp is not None]
        if 0 <= subj_idx < len(inputs):
            return _mesh_from_hou_geo(inputs[subj_idx].geometry())
    return None


def _append_mesh_part(geo, points, faces, part_name, colors=None, alpha=None, scalars=None):
    """Append a surface mesh into geo with primitive group & 'part' string attribute."""
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return

    pt_offset = len(geo.points())
    prim_offset = len(geo.prims())

    geo.createPoints(pts.tolist())
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and len(faces) > 0:
        shifted = (faces.astype(np.int32) + pt_offset).tolist()
        geo.createPolygons(shifted, True)
    elif faces:
        for f in faces:
            poly = geo.createPolygon()
            for vi in f:
                poly.addVertex(geo.point(int(vi) + pt_offset))

    n_new_prims = len(geo.prims()) - prim_offset
    if n_new_prims > 0:
        if geo.findPrimAttrib("part") is None:
            geo.addAttrib(hou.attribType.Prim, "part", "")
        grp = geo.findPrimGroup(part_name)
        if grp is None:
            grp = geo.createPrimGroup(part_name)
        new_prims = geo.prims()[prim_offset:]
        grp.add(new_prims)
        for pr in new_prims:
            pr.setAttribValue("part", part_name)

    total_pts = len(geo.points())
    if colors is not None:
        if geo.findPointAttrib("Cd") is None:
            geo.addAttrib(hou.attribType.Point, "Cd", (0.8, 0.8, 0.8))
        cd_all = np.frombuffer(
            geo.pointFloatAttribValuesAsString("Cd"), dtype=np.float32
        ).reshape(total_pts, 3).copy()
        col_arr = np.asarray(colors, dtype=np.float32)
        if col_arr.ndim == 1 and col_arr.size == 3:
            cd_all[pt_offset:pt_offset + n_pts] = col_arr[None, :]
        elif col_arr.shape == (n_pts, 3):
            cd_all[pt_offset:pt_offset + n_pts] = col_arr
        geo.setPointFloatAttribValuesFromString("Cd", np.ascontiguousarray(cd_all).tobytes())

    if alpha is not None:
        if geo.findPointAttrib("Alpha") is None:
            geo.addAttrib(hou.attribType.Point, "Alpha", 1.0)
        al_all = np.frombuffer(
            geo.pointFloatAttribValuesAsString("Alpha"), dtype=np.float32
        ).copy()
        al_all[pt_offset:pt_offset + n_pts] = float(np.clip(alpha, 0.0, 1.0))
        geo.setPointFloatAttribValuesFromString("Alpha", np.ascontiguousarray(al_all).tobytes())

    if scalars:
        for name, arr in scalars.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim != 1 or len(a) != n_pts:
                continue
            if geo.findPointAttrib(name) is None:
                geo.addAttrib(hou.attribType.Point, name, 0.0)
            s_all = np.frombuffer(
                geo.pointFloatAttribValuesAsString(name), dtype=np.float32
            ).copy()
            s_all[pt_offset:pt_offset + n_pts] = a
            geo.setPointFloatAttribValuesFromString(name, np.ascontiguousarray(s_all).tobytes())


def _set_detail(geo, name, value):
    if geo.findGlobalAttrib(name) is None:
        if isinstance(value, str):
            geo.addAttrib(hou.attribType.Global, name, "")
        elif isinstance(value, bool):
            geo.addAttrib(hou.attribType.Global, name, 0)
        elif isinstance(value, int):
            geo.addAttrib(hou.attribType.Global, name, 0)
        else:
            geo.addAttrib(hou.attribType.Global, name, 0.0)
    geo.setGlobalAttribValue(name, int(value) if isinstance(value, bool) else value)


def _cook_atlas_correspondence_qa(node, geo, atlas_dir, tmpl):
    """Build Correspondence QA view comparing Atlas Template, Deformed Atlas, and Original Subject."""
    report = _cached_json(node, "atlas_report", os.path.join(atlas_dir, "atlas_report.json"))
    subj_dir = os.path.join(atlas_dir, "subjects")

    subj_entries = []
    if isinstance(report, dict) and isinstance(report.get("subjects"), list) and report["subjects"]:
        for sq in report["subjects"]:
            sname = str(sq.get("name", ""))
            safe = "".join(c if (c.isalnum() or c in "_-.") else ("_" if c.isspace() else "") for c in sname) or "subject"
            fpath = os.path.join(subj_dir, f"{safe}_resampled.vtk")
            if not os.path.isfile(fpath):
                fpath = os.path.join(subj_dir, f"{sname}_resampled.vtk")
            subj_entries.append({"name": sname, "path": fpath, "report": sq})
    else:
        for fpath in sorted(glob.glob(os.path.join(subj_dir, "*_resampled.vtk"))):
            sname = os.path.basename(fpath)[:-len("_resampled.vtk")]
            subj_entries.append({"name": sname, "path": fpath, "report": {}})

    if not subj_entries:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        return True

    idx = int(np.clip(node.evalParm("atlas_subject_idx"), 0, len(subj_entries) - 1))
    entry = subj_entries[idx]
    subj_name = entry["name"]
    deformed = _cached_mesh(node, f"qa_def_{idx}", entry["path"])
    if deformed is None:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        return True

    def_pts = deformed["points"]
    def_faces = deformed["faces"]
    tmpl_pts = tmpl["points"]
    tmpl_faces = tmpl["faces"]

    orig_mesh = _find_original_subject_mesh(node, atlas_dir, subj_name, idx)
    sq_rep = entry["report"] if isinstance(entry["report"], dict) else {}
    xf = sq_rep.get("procrustesTransform")
    has_orig = orig_mesh is not None and len(orig_mesh["points"]) > 0
    aligned_exact = False
    orig_pts = None
    orig_faces = None
    if has_orig:
        orig_faces = orig_mesh["faces"]
        if isinstance(xf, dict) and xf.get("rotation") and xf.get("translation"):
            orig_pts = _apply_procrustes_dict(orig_mesh["points"], xf)
            aligned_exact = True
        else:
            p_raw = np.asarray(orig_mesh["points"], dtype=np.float64)
            mu_raw = p_raw.mean(axis=0)
            mu_def = def_pts.mean(axis=0)
            r_raw = np.sqrt(np.mean(np.sum((p_raw - mu_raw) ** 2, axis=1)))
            r_def = np.sqrt(np.mean(np.sum((def_pts - mu_def) ** 2, axis=1)))
            sc = (r_def / r_raw) if r_raw > 1e-12 else 1.0
            orig_pts = sc * (p_raw - mu_raw) + mu_def

    surf_err = _nearest_vertex_dist_mm(def_pts, orig_pts) if has_orig else np.zeros((len(def_pts),), dtype=np.float64)
    disp_from_mean = (
        np.linalg.norm(def_pts - tmpl_pts, axis=1)
        if len(def_pts) == len(tmpl_pts)
        else np.zeros((len(def_pts),), dtype=np.float64)
    )
    corr_rgb = _template_corr_rgb(tmpl_pts)

    display_mode = node.parm("atlas_qa_display").evalAsString() if node.parm("atlas_qa_display") else "overlay"
    color_mode = node.parm("atlas_qa_color").evalAsString() if node.parm("atlas_qa_color") else "surface_error_mm"
    subj_alpha = float(node.evalParm("atlas_qa_subject_alpha")) if node.parm("atlas_qa_subject_alpha") else 0.45

    if color_mode == "distinct":
        def_col = np.array([0.12, 0.78, 0.95], dtype=np.float32)   # Cyan: deformed atlas
        orig_col = np.array([0.98, 0.48, 0.14], dtype=np.float32)  # Orange: original subject
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)  # Cool gray: atlas template
    elif color_mode == "corr_rgb":
        tmpl_col = corr_rgb
        def_col = corr_rgb if len(corr_rgb) == len(def_pts) else np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    elif color_mode == "displacement_mm":
        def_col = scalar_to_rgb(disp_from_mean)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    else:  # surface_error_mm
        def_col = scalar_to_rgb(surf_err) if has_orig else scalar_to_rgb(disp_from_mean)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = corr_rgb

    def_scalars = {
        "surface_error_mm": surf_err,
        "displacement_mm": disp_from_mean,
    }

    geo.clear()
    if display_mode == "deformed_only":
        _append_mesh_part(geo, def_pts, def_faces, "deformed_atlas", colors=def_col, alpha=1.0, scalars=def_scalars)
    elif display_mode == "subject_only":
        if has_orig:
            _append_mesh_part(geo, orig_pts, orig_faces, "original_subject", colors=orig_col, alpha=1.0)
        else:
            _append_mesh_part(geo, def_pts, def_faces, "deformed_atlas", colors=def_col, alpha=1.0, scalars=def_scalars)
    elif display_mode == "side_by_side":
        span_x = float(max(1e-3, tmpl_pts[:, 0].max() - tmpl_pts[:, 0].min()))
        step = np.array([1.2 * span_x, 0.0, 0.0], dtype=np.float64)
        _append_mesh_part(geo, tmpl_pts - step, tmpl_faces, "atlas_template", colors=tmpl_col, alpha=1.0)
        _append_mesh_part(geo, def_pts, def_faces, "deformed_atlas", colors=def_col, alpha=1.0, scalars=def_scalars)
        if has_orig:
            _append_mesh_part(geo, orig_pts + step, orig_faces, "original_subject", colors=orig_col, alpha=1.0)
    else:  # overlay
        _append_mesh_part(geo, def_pts, def_faces, "deformed_atlas", colors=def_col, alpha=1.0, scalars=def_scalars)
        if has_orig:
            _append_mesh_part(geo, orig_pts, orig_faces, "original_subject", colors=orig_col, alpha=subj_alpha)

    _set_detail(geo, "qa_subject_name", subj_name)
    _set_detail(geo, "qa_subject_idx", idx)
    _set_detail(geo, "qa_n_subjects", len(subj_entries))
    _set_detail(geo, "qa_has_original_subject", has_orig)
    _set_detail(geo, "qa_aligned_exact", aligned_exact)
    if has_orig and len(surf_err) > 0:
        _set_detail(geo, "qa_surface_err_mean_mm", float(np.mean(surf_err)))
        _set_detail(geo, "qa_surface_err_median_mm", float(np.median(surf_err)))
        _set_detail(geo, "qa_surface_err_p95_mm", float(np.percentile(surf_err, 95.0)))
        _set_detail(geo, "qa_surface_err_max_mm", float(np.max(surf_err)))
    if sq_rep:
        _set_detail(geo, "qa_slices_unique", int(sq_rep.get("slicesUnique", 0)))
        _set_detail(geo, "qa_slices_total", int(sq_rep.get("slicesTotal", 0)))
        _set_detail(geo, "qa_missing", int(sq_rep.get("missing", 0)))
        _set_detail(geo, "qa_inverted_faces", int(sq_rep.get("invertedFaces", 0)))
        _set_detail(geo, "qa_total_faces", int(sq_rep.get("totalFaces", 0)))
        _set_detail(geo, "qa_sym_dirichlet", float(sq_rep.get("symDirichlet", 0.0)))
        _set_detail(geo, "qa_phi_exact", bool(sq_rep.get("phiExact", True)))
        qa_obj = sq_rep.get("qa", {}) if isinstance(sq_rep.get("qa"), dict) else {}
        _set_detail(geo, "qa_verdict", str(qa_obj.get("verdict", "OK")))
    return True


def _cook_atlas(node, geo):
    view = node.parm("atlas_view").evalAsString()
    color_mode = node.parm("atlas_color").evalAsString()

    if view == "inputs":
        geo.clear()
        for inp in node.inputs():
            if inp is not None and inp.geometry() is not None:
                geo.merge(inp.geometry())
        return True

    atlas_dir = _atlas_dir_for_node(node)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    tmpl = _cached_mesh(node, "atlas_template", tmpl_path)
    if tmpl is None:
        return False

    if view == "correspondence_qa":
        return _cook_atlas_correspondence_qa(node, geo, atlas_dir, tmpl)

    ssm = _cached_ssm(node, atlas_dir)
    scalars = dict(tmpl["scalars"])
    vectors = dict(tmpl["vectors"])

    if view == "template" or ssm is None:
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], scalars, vectors, color_by=cb)
        return True

    if view == "subject_morph":
        subj_dir = os.path.join(atlas_dir, "subjects")
        subj_files = sorted(glob.glob(os.path.join(subj_dir, "*_resampled.vtk")))
        if not subj_files:
            populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], scalars, vectors)
            return True
        idx = int(np.clip(node.evalParm("atlas_subject_idx"), 0, len(subj_files) - 1))
        subj_mesh = _cached_mesh(node, f"subj_{idx}", subj_files[idx])
        t = float(np.clip(node.evalParm("atlas_morph_t"), 0.0, 1.0))
        X0 = tmpl["points"]
        X1 = subj_mesh["points"]
        if len(X0) == len(X1):
            Xt = (1.0 - t) * X0 + t * X1
            dvec = Xt - X0
            scalars["mode_displacement_mm"] = np.linalg.norm(dvec, axis=1)
            vectors["mode_displacement_vec"] = dvec
        else:
            Xt = X1
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, Xt, tmpl["faces"], scalars, vectors, color_by=cb)
        if geo.findGlobalAttrib("atlas_subject_name") is None:
            geo.addAttrib(hou.attribType.Global, "atlas_subject_name", "")
        geo.setGlobalAttribValue("atlas_subject_name", os.path.basename(subj_files[idx]))
        return True

    # Live PCA Mode Explorer (view == "pca")
    mean_pts = ssm["meanShape"]
    n_modes = ssm["nModes"]
    pts = mean_pts.copy()
    for k in range(1, 7):
        if k > n_modes:
            break
        sd_val = float(node.evalParm(f"pca_mode_{k}"))
        if abs(sd_val) > 1e-9:
            pts += (sd_val * float(ssm["stdDevs"][k - 1])) * ssm["modes"][k - 1]

    dvec = pts - mean_pts
    dmag = np.linalg.norm(dvec, axis=1)
    scalars["pointwise_variance"] = ssm["pointwiseVariance"]
    scalars["rms_displacement_mm"] = ssm["pointwiseRmsDisp"]
    scalars["mode_displacement_mm"] = dmag
    vectors["mode_displacement_vec"] = dvec

    cb = color_mode if color_mode != "none" else None
    populate_geo_from_mesh(geo, pts, tmpl["faces"], scalars, vectors, color_by=cb)

    # Stamp SSM summary detail attributes
    if geo.findGlobalAttrib("ssm_n_subjects") is None:
        geo.addAttrib(hou.attribType.Global, "ssm_n_subjects", 0)
    if geo.findGlobalAttrib("ssm_n_modes") is None:
        geo.addAttrib(hou.attribType.Global, "ssm_n_modes", 0)
    geo.setGlobalAttribValue("ssm_n_subjects", int(ssm["nSubjects"]))
    geo.setGlobalAttribValue("ssm_n_modes", int(n_modes))
    return True


# ---------------------------------------------------------------------------
# Out-of-Sample Projection Cook
# ---------------------------------------------------------------------------

def _cook_project(node, geo):
    out_dir = _mode_output_dir(node, "project")
    meta_path = os.path.join(out_dir, ".ims_run_meta.json")
    if not os.path.isfile(meta_path):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    stem = meta.get("stem", "project_subject")
    vtk_path = os.path.join(out_dir, f"{stem}_projected.vtk")
    m = _cached_mesh(node, "projected", vtk_path)
    if m is None:
        return False

    color_by = "residual_mm" if node.evalParm("project_color_residual") else None
    populate_geo_from_mesh(geo, m["points"], m["faces"], m["scalars"], m["vectors"], color_by=color_by)

    proj_json = os.path.join(out_dir, f"{stem}_projection.json")
    if os.path.isfile(proj_json):
        try:
            with open(proj_json, "r", encoding="utf-8") as jf:
                pdata = json.load(jf)
            for key in ("meanResidualMM", "medianResidualMM", "p95ResidualMM", "maxResidualMM", "mahalanobisDist"):
                if key in pdata:
                    if geo.findGlobalAttrib(key) is None:
                        geo.addAttrib(hou.attribType.Global, key, 0.0)
                    geo.setGlobalAttribValue(key, float(pdata[key]))
        except Exception:
            pass
    return True


# ---------------------------------------------------------------------------
# Main cook entry called from PythonCook section
# ---------------------------------------------------------------------------

def cook(node, geo):
    mode = node.parm("mode").evalAsString()
    if mode == "pairwise":
        loaded = _cook_pairwise(node, geo)
    elif mode == "atlas":
        loaded = _cook_atlas(node, geo)
    else:
        loaded = _cook_project(node, geo)

    if not loaded:
        # Before first run: show passthrough Input 0 (or empty) with optional overlays
        if node.parm("passthrough").evalAsString() == "empty":
            geo.clear()
        else:
            inputs = node.inputs()
            geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
            geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None
            if geo_a is not None:
                if node.evalParm("show_boundary_loops"):
                    stats = analyze_geometry_topology(geo_a)
                    add_boundary_loops_overlay(geo, geo_a, stats["loop_vertex_lists"])
                _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=True, include_b=False)
