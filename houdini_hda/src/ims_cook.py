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

def _cook_atlas(node, geo):
    view = node.parm("atlas_view").evalAsString()
    color_mode = node.parm("atlas_color").evalAsString()

    if view == "inputs":
        geo.clear()
        for inp in node.inputs():
            if inp is not None and inp.geometry() is not None:
                geo.merge(inp.geometry())
        return True

    atlas_dir = node.evalParm("atlas_model_dir").strip() or _mode_output_dir(node, "atlas")
    atlas_dir = os.path.abspath(atlas_dir)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    tmpl = _cached_mesh(node, "atlas_template", tmpl_path)
    if tmpl is None:
        return False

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
