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
    for k in [k for k in c if isinstance(k, str) and k.startswith(prefix)]:
        c.pop(k, None)


def _file_stamp(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _model_stamp(atlas_dir, ssm):
    """Recheck the whole fitted run if any verified input changes between cooks."""
    files = ssm["verifiedFiles"]
    if not files:
        files = ("ssm_modes.bin", "atlas_report.json")
    else:
        files = (*files, "atlas_manifest.json",
                 *(name for name in _ATLAS_SIDECARS if name not in files
                   and os.path.exists(os.path.join(atlas_dir, name))))
    return tuple(_file_stamp(os.path.join(atlas_dir, name)) for name in files)


def _cached_mesh(node, key, path):
    if not path or not os.path.isfile(path):
        return None
    mtime = _file_stamp(path)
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
    full_key = f"{node.path()}::ssm"
    c = _cache()
    entry = c.get(full_key)
    if (entry is not None and entry["path"] == bin_path and "verifiedFiles" in entry["data"]
            and entry["mtime"] == _model_stamp(atlas_dir, entry["data"])):
        return entry["data"]
    data = load_ssm_model(atlas_dir)
    c[full_key] = {"path": bin_path, "mtime": _model_stamp(atlas_dir, data), "data": data}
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


_SCALAR_LEGEND_META = {
    "displacement_mm": ("Displacement", "mm", "sequential"),
    "mapped_valid": ("Mapped Valid", "0/1", "sequential"),
    "rms_displacement_mm": ("RMS Displacement", "mm", "sequential"),
    "pointwise_variance": ("Pointwise Variance", "mm^2", "sequential"),
    "mode_displacement_mm": ("Mode Displacement", "mm", "sequential"),
    "residual_mm": ("Projection Residual", "mm", "sequential"),
}


def _show_filenames(node):
    p = node.parm("label_show_filenames")
    return bool(p.eval()) if p is not None else True


def _short_label(name, show_fn=True, max_len=28):
    s = str(name or "").strip()
    if not s:
        return ""
    if not show_fn:
        s = os.path.splitext(os.path.basename(s))[0]
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _geo_top_anchor(src_geo, lift=0.08):
    if src_geo is None or len(src_geo.points()) == 0:
        return None
    bb = src_geo.boundingBox()
    lo = bb.minvec()
    hi = bb.maxvec()
    corners = np.array([[lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]], dtype=np.float64)
    return bbox_top_anchor(corners, lift=lift)


def _stamp_scalar_legend(geo, scalars, color_key, title=None, units=None, palette=None):
    if not color_key or color_key == "none" or not scalars or color_key not in scalars:
        stamp_legend_meta(geo, active=False)
        return
    arr = np.asarray(scalars[color_key], dtype=np.float64)
    if arr.size == 0:
        stamp_legend_meta(geo, active=False)
        return
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    meta_t, meta_u, meta_p = _SCALAR_LEGEND_META.get(color_key, (color_key, "", "sequential"))
    stamp_legend_meta(
        geo,
        active=True,
        title=title if title is not None else meta_t,
        units=units if units is not None else meta_u,
        vmin=vmin,
        vmax=vmax,
        palette=palette if palette is not None else meta_p,
    )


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


def _append_atlas_landmark_overlay(geo, node, atlas_dir=None, pts_override=None, view="inputs"):
    """Draw cohort picked landmarks (inputs view) or exported atlas landmarks (template/pca views)."""
    if not node.evalParm("show_landmarks"):
        return
    if geo.findPointAttrib("Cd") is None:
        geo.addAttrib(hou.attribType.Point, "Cd", (0.75, 0.75, 0.75))

    palette = [
        (1.0, 0.85, 0.10), (0.15, 0.88, 1.0), (1.0, 0.35, 0.55),
        (0.35, 1.0, 0.45), (0.95, 0.55, 0.15), (0.75, 0.45, 1.0),
    ]

    if view == "inputs":
        _per_idx, _per_name, groups = _collect_atlas_multiparm_landmarks(node)
        if not groups:
            return
        inputs = [inp for inp in node.inputs() if inp is not None]
        for gi, grp in enumerate(groups):
            col = palette[gi % len(palette)]
            anchors = []
            for s_idx, _s_name, idxs in grp["picks"]:
                if not (0 <= s_idx < len(inputs)):
                    continue
                src_geo = inputs[s_idx].geometry()
                if src_geo is None or len(src_geo.points()) == 0:
                    continue
                valid_idxs = [vi for vi in idxs if 0 <= vi < len(src_geo.points())]
                if not valid_idxs:
                    continue
                if len(valid_idxs) >= 2:
                    poly = geo.createPolygon(is_closed=False)
                    for vi in valid_idxs:
                        pt = geo.createPoint()
                        pt.setPosition(src_geo.point(vi).position())
                        pt.setAttribValue("Cd", col)
                        poly.addVertex(pt)
                else:
                    pt = geo.createPoint()
                    pt.setPosition(src_geo.point(valid_idxs[0]).position())
                    pt.setAttribValue("Cd", col)
                anchors.append(src_geo.point(valid_idxs[0]).position())
            if len(anchors) >= 2:
                poly = geo.createPolygon(is_closed=False)
                for pos in anchors:
                    pt = geo.createPoint()
                    pt.setPosition(pos)
                    pt.setAttribValue("Cd", (0.2, 1.0, 0.3))
                    poly.addVertex(pt)
        return

    if not atlas_dir:
        return
    pin_path = os.path.join(atlas_dir, "atlas_template.pinned")
    mrk_path = os.path.join(atlas_dir, "atlas_template.mrk.json")
    lm_coords = []
    if os.path.isfile(pin_path) and pts_override is not None and len(pts_override) > 0:
        try:
            with open(pin_path, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    toks = [int(t) for t in ln.replace(",", " ").split() if t.lstrip("-").isdigit()]
                    if toks and 0 <= toks[0] < len(pts_override):
                        lm_coords.append(pts_override[toks[0]])
        except Exception:
            lm_coords = []
    elif os.path.isfile(mrk_path):
        try:
            with open(mrk_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for m in data.get("markups", []):
                for cp in m.get("controlPoints", []):
                    pos = cp.get("position")
                    if pos and len(pos) == 3:
                        lm_coords.append(np.asarray(pos, dtype=np.float64))
        except Exception:
            lm_coords = []

    if not lm_coords:
        return
    span = float(np.max(np.ptp(pts_override, axis=0))) if (pts_override is not None and len(pts_override) > 0) else 10.0
    rad = max(1e-4, 0.012 * span)
    for li, pos in enumerate(lm_coords):
        col = palette[li % len(palette)]
        p = np.asarray(pos, dtype=np.float64)
        for axis in range(3):
            d = np.zeros(3, dtype=np.float64)
            d[axis] = rad
            poly = geo.createPolygon(is_closed=False)
            p0 = geo.createPoint()
            p0.setPosition((p - d).tolist())
            p0.setAttribValue("Cd", col)
            p1 = geo.createPoint()
            p1.setPosition((p + d).tolist())
            p1.setAttribValue("Cd", col)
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


def _pairwise_qa_bundle(node, out_dir, orig_a, map_a, orig_b, direction="mapped_a"):
    """Compute & cache bidirectional surface error + local distortion for Pairwise QA."""
    if orig_a is None or orig_b is None or not len(orig_b["points"]):
        raise hou.NodeError("Correspondence QA requires both original meshes in OBJ or VTK format.")
    if len(orig_a["points"]) != len(map_a["points"]):
        raise hou.NodeError("Original and mapped surfaces have different point counts. Clean the inputs before matching.")
    ckey = f"{node.path()}::pw_qa::{direction}::{out_dir}"
    cache = _cache()
    if ckey in cache:
        return cache[ckey]
    pts_a = orig_a["points"]
    def_pts = map_a["points"]
    faces_a = map_a["faces"]
    disp = np.linalg.norm(def_pts - pts_a, axis=1)
    dist = _compute_local_distortion(pts_a, def_pts, faces_a)
    fwd_err = _point_to_triangles_dist_mm(def_pts, orig_b["points"], orig_b["faces"])
    rev_err = _point_to_triangles_dist_mm(orig_b["points"], def_pts, faces_a)
    bundle = {
        "orig_a_pts": pts_a,
        "def_pts": def_pts,
        "faces_a": faces_a,
        "has_orig": True,
        "orig_pts": orig_b["points"],
        "orig_faces": orig_b["faces"],
        "fwd_err": fwd_err,
        "rev_err": rev_err,
        "disp_from_mean": disp,
        "distortion": dist,
    }
    cache[ckey] = bundle
    return bundle


def _compute_pairwise_qa_colors(node, bundle, color_mode):
    """Compute (a_col, map_col, b_col, vmin_u, vmax_u) matching SSM Correspondence QA."""
    sm = node.parm("pairwise_qa_color_scale").evalAsString() if node.parm("pairwise_qa_color_scale") else "auto"
    fmax = max(1e-4, float(node.evalParm("pairwise_qa_color_max"))) if node.parm("pairwise_qa_color_max") else 5.0
    use_fixed = (sm == "fixed")
    freq = float(node.evalParm("pairwise_qa_pattern_freq")) if node.parm("pairwise_qa_pattern_freq") else 8.0
    tmpl_pts = bundle["orig_a_pts"]
    def_pts = bundle["def_pts"]
    has_orig = bundle["has_orig"]
    fwd_err = bundle["fwd_err"]
    rev_err = bundle["rev_err"]
    disp = bundle["disp_from_mean"]
    dist = bundle["distortion"]
    inv_v = dist["is_inverted_v"] > 0.5
    magenta = np.array([1.0, 0.0, 0.85], dtype=np.float32)

    vmin_u, vmax_u = 0.0, 0.0
    if color_mode == "distinct":
        def_col = np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.98, 0.48, 0.14], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    elif color_mode == "corr_rgb":
        corr = _template_corr_rgb(tmpl_pts)
        tmpl_col = corr
        def_col = corr if len(corr) == len(def_pts) else np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    elif color_mode in ("checkerboard", "stripes"):
        pat = _template_pattern_rgb(tmpl_pts, mode=color_mode, freq=freq)
        tmpl_col = pat
        def_col = pat if len(pat) == len(def_pts) else np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    elif color_mode == "displacement_mm":
        vmin_u = 0.0
        vmax_u = fmax if use_fixed else (float(np.max(disp)) if len(disp) else 1.0)
        def_col = scalar_to_rgb(disp, vmin=vmin_u, vmax=vmax_u)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    elif color_mode == "distortion_area":
        lar = dist["log_area_ratio_v"]
        vabs = fmax if use_fixed else None
        def_col = diverging_scalar_to_rgb(lar, vabs=vabs)
        if np.any(inv_v):
            def_col = def_col.copy()
            def_col[inv_v] = magenta
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(lar), 98.0)) if len(lar) else 1.0)
        vmin_u = -vmax_u
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.92, 0.92, 0.92], dtype=np.float32)
    elif color_mode == "distortion_sd":
        sd_excess = np.maximum(0.0, dist["sym_dir_v"] - 2.0)
        vmin_u = 0.0
        vmax_u = fmax if use_fixed else (float(np.percentile(sd_excess, 98.0)) if len(sd_excess) else 1.0)
        if vmax_u < 1e-6:
            vmax_u = float(np.max(sd_excess)) if len(sd_excess) else 1.0
        def_col = scalar_to_rgb(sd_excess, vmin=vmin_u, vmax=vmax_u)
        if np.any(inv_v):
            def_col = def_col.copy()
            def_col[inv_v] = magenta
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    else:  # surface_error_mm
        vals = fwd_err if has_orig else disp
        vmin_u = 0.0
        if use_fixed:
            vmax_u = fmax
        else:
            vmax_u = float(np.max(vals)) if len(vals) else 1.0
            if has_orig and len(rev_err):
                vmax_u = max(vmax_u, float(np.max(rev_err)))
        def_col = scalar_to_rgb(vals, vmin=vmin_u, vmax=vmax_u)
        orig_col = (
            scalar_to_rgb(rev_err, vmin=vmin_u, vmax=vmax_u)
            if (has_orig and len(rev_err) == len(bundle["orig_pts"]))
            else np.array([0.82, 0.82, 0.82], dtype=np.float32)
        )
        tmpl_col = _template_corr_rgb(tmpl_pts)
    return tmpl_col, def_col, orig_col, vmin_u, vmax_u


def _cook_pairwise_correspondence_qa(node, geo, out_dir, meta, orig_a, map_a, orig_b, lbl_a, lbl_b):
    """Build SSM-parity Correspondence QA view for Pairwise matching."""
    display = node.parm("pairwise_qa_display").evalAsString() if node.parm("pairwise_qa_display") else "overlay"
    qcolor = node.parm("pairwise_qa_color").evalAsString() if node.parm("pairwise_qa_color") else "surface_error_mm"
    subj_alpha = float(node.evalParm("pairwise_qa_target_alpha")) if node.parm("pairwise_qa_target_alpha") else 0.35

    bundle = _pairwise_qa_bundle(node, out_dir, orig_a, map_a, orig_b)
    tmpl_col, def_col, orig_col, vmin_u, vmax_u = _compute_pairwise_qa_colors(node, bundle, qcolor)

    geo.clear()
    anchors = []
    def_pts = bundle["def_pts"]
    a_pts = bundle["orig_a_pts"]
    b_pts = bundle["orig_pts"]
    has_b = bundle["has_orig"]

    def_scalars = {
        "surface_error_mm": bundle["fwd_err"],
        "displacement_mm": bundle["disp_from_mean"],
        "log_area_ratio": bundle["distortion"]["log_area_ratio_v"],
        "sym_dirichlet": bundle["distortion"]["sym_dir_v"],
    }
    b_scalars = {"surface_error_mm": bundle["rev_err"]} if has_b else None

    if display == "mapped_only":
        _append_mesh_part(geo, def_pts, bundle["faces_a"], "mapped_a", def_col, 1.0, def_scalars)
        anchors.append({"text": f"Mapped {lbl_a} -> {lbl_b}", "pos": bbox_top_anchor(def_pts), "color": [0.95, 0.95, 0.95]})
    elif display == "side_by_side":
        span_x = float(np.ptp(def_pts[:, 0])) if len(def_pts) else 10.0
        step = np.array([max(span_x * 1.25, 1.0), 0.0, 0.0], dtype=np.float64)
        _append_mesh_part(geo, a_pts - step, bundle["faces_a"], "input_a", tmpl_col, 1.0)
        anchors.append({"text": f"Input A: {lbl_a}", "pos": bbox_top_anchor(a_pts - step), "color": [0.75, 0.85, 0.95]})
        _append_mesh_part(geo, def_pts, bundle["faces_a"], "mapped_a", def_col, 1.0, def_scalars)
        anchors.append({"text": f"Mapped {lbl_a} -> {lbl_b}", "pos": bbox_top_anchor(def_pts), "color": [0.25, 0.92, 1.0]})
        if has_b:
            _append_mesh_part(geo, b_pts + step, bundle["orig_faces"], "input_b", orig_col, 1.0, b_scalars)
            anchors.append({"text": f"Target B: {lbl_b}", "pos": bbox_top_anchor(b_pts + step), "color": [1.0, 0.65, 0.3]})
    else:  # overlay
        _append_mesh_part(geo, def_pts, bundle["faces_a"], "mapped_a", def_col, 1.0, def_scalars)
        if has_b:
            _append_mesh_part(geo, b_pts, bundle["orig_faces"], "input_b", orig_col, subj_alpha, b_scalars)
        anchors.append({"text": f"Mapped {lbl_a} vs {lbl_b} (Overlay)", "pos": bbox_top_anchor(def_pts), "color": [0.95, 0.95, 0.95]})

    mean_err = float(np.mean(bundle["fwd_err"])) if len(bundle["fwd_err"]) else 0.0
    p95_err = float(np.percentile(bundle["fwd_err"], 95.0)) if len(bundle["fwd_err"]) else 0.0
    _set_detail(geo, "qa_fwd_mean_mm", mean_err)
    _set_detail(geo, "qa_fwd_p95_mm", p95_err)
    if qcolor == "distinct":
        sw = [
            {"label": f"Mapped {lbl_a}", "color": [0.12, 0.78, 0.95]},
            {"label": f"Target {lbl_b}", "color": [0.98, 0.48, 0.14]},
        ]
        if display == "side_by_side":
            sw.insert(0, {"label": f"Input {lbl_a}", "color": [0.65, 0.72, 0.80]})
        stamp_legend_meta(geo, active=True, title="Pairwise QA", palette="categorical", swatches=sw)
    else:
        _stamp_qa_legend(geo, qcolor, vmin_u, vmax_u, has_template=(display == "side_by_side"))
    stamp_labels_meta(
        geo,
        banner=f"Pairwise QA | {lbl_a} -> {lbl_b} | Mean P2T: {mean_err:.3f} mm (p95: {p95_err:.3f} mm)",
        anchors=anchors,
    )
    return True


def _cook_pairwise(node, geo):
    view = node.parm("pairwise_view").evalAsString()
    color_mode = node.parm("pairwise_color").evalAsString()
    inputs = node.inputs()
    geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
    geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None

    show_fn = _show_filenames(node)
    if view == "input_a":
        if geo_a is not None:
            geo.clear()
            geo.merge(geo_a)
            if node.evalParm("show_boundary_loops"):
                stats = analyze_geometry_topology(geo_a)
                add_boundary_loops_overlay(geo, geo_a, stats["loop_vertex_lists"])
            _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=True, include_b=False)
            stamp_legend_meta(geo, active=False)
            pos_a = _geo_top_anchor(geo_a)
            anchors = [{"text": "Input 0 (Mesh A)", "pos": pos_a, "color": [0.95, 0.95, 0.95]}] if pos_a else []
            stamp_labels_meta(geo, banner="Pairwise | Input 0 (Mesh A)", anchors=anchors)
        return True

    if view == "input_b":
        if geo_b is not None:
            geo.clear()
            geo.merge(geo_b)
            if node.evalParm("show_boundary_loops"):
                stats = analyze_geometry_topology(geo_b)
                add_boundary_loops_overlay(geo, geo_b, stats["loop_vertex_lists"])
            _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=False, include_b=True)
            stamp_legend_meta(geo, active=False)
            pos_b = _geo_top_anchor(geo_b)
            anchors = [{"text": "Input 1 (Mesh B)", "pos": pos_b, "color": [0.95, 0.95, 0.95]}] if pos_b else []
            stamp_labels_meta(geo, banner="Pairwise | Input 1 (Mesh B)", anchors=anchors)
        return True

    if view == "both_inputs":
        geo.clear()
        anchors = []
        if geo_a is not None:
            geo.merge(geo_a)
            pa = _geo_top_anchor(geo_a)
            if pa:
                anchors.append({"text": "Mesh A (Input 0)", "pos": pa, "color": [1.0, 0.85, 0.2]})
        if geo_b is not None:
            geo.merge(geo_b)
            pb = _geo_top_anchor(geo_b)
            if pb:
                anchors.append({"text": "Mesh B (Input 1)", "pos": pb, "color": [0.2, 0.85, 1.0]})
        _append_landmark_overlay(geo, node, geo_a, geo_b, include_a=True, include_b=True)
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Pairwise | Both Inputs + Landmarks", anchors=anchors)
        return True

    out_dir = _mode_output_dir(node, "pairwise")
    meta_path = os.path.join(out_dir, ".ims_run_meta.json")
    if not os.path.isfile(meta_path):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("geom_type") == "curve":
        return _cook_curve_pairwise(node, geo, out_dir, view, color_mode)

    if not os.path.isfile(os.path.join(out_dir, "metrics.json")):
        return False

    mapped_a_path = _find_mapped_file(out_dir, meta.get("stem_a", "mesh_a"))
    mapped_b_path = _find_mapped_file(out_dir, meta.get("stem_b", "mesh_b"))

    lbl_a = _short_label(meta.get("stem_a", "Mesh A"), show_fn)
    lbl_b = _short_label(meta.get("stem_b", "Mesh B"), show_fn)

    if view == "correspondence_qa":
        orig_a = _cached_mesh(node, "orig_a", meta.get("path_a", ""))
        map_a = _cached_mesh(node, "mapped_a", mapped_a_path)
        orig_b = _cached_mesh(node, "orig_b", meta.get("path_b", ""))
        if map_a is None:
            return False
        return _cook_pairwise_correspondence_qa(node, geo, out_dir, meta, orig_a, map_a, orig_b, lbl_a, lbl_b)

    if view in ("mapped_a", "mapped_b"):
        forward = view == "mapped_a"
        src, dst = ("a", "b") if forward else ("b", "a")
        label, target = (lbl_a, lbl_b) if forward else (lbl_b, lbl_a)
        m = _cached_mesh(node, view, mapped_a_path if forward else mapped_b_path)
        if m is None:
            return False
        if color_mode in ("surface_error_mm", "distortion_area", "distortion_sd", "corr_rgb", "checkerboard", "stripes"):
            original = _cached_mesh(node, "orig_" + src, meta.get("path_" + src, ""))
            reference = _cached_mesh(node, "orig_" + dst, meta.get("path_" + dst, ""))
            bundle = _pairwise_qa_bundle(node, out_dir, original, m, reference, direction=view)
            _, def_col, _, vmin_u, vmax_u = _compute_pairwise_qa_colors(node, bundle, color_mode)
            geo.clear()
            _append_mesh_part(geo, m["points"], m["faces"], view, def_col, 1.0, {
                "surface_error_mm": bundle["fwd_err"],
                "displacement_mm": bundle["disp_from_mean"],
                "log_area_ratio": bundle["distortion"]["log_area_ratio_v"],
                "sym_dirichlet": bundle["distortion"]["sym_dir_v"],
            })
            _stamp_qa_legend(geo, color_mode, vmin_u, vmax_u, has_template=False)
        else:
            cb = color_mode if color_mode != "none" else None
            scalars, vectors = dict(m["scalars"]), dict(m["vectors"])
            if cb == "mapped_valid" and cb not in scalars:
                raise hou.NodeError("Mapped Valid requires a VTK input with solver-exported point flags.")
            if cb == "displacement_mm" and cb not in scalars:
                original = _cached_mesh(node, "orig_" + src, meta.get("path_" + src, ""))
                if original is None or len(original["points"]) != len(m["points"]):
                    raise hou.NodeError("Displacement requires the matching original OBJ or VTK mesh.")
                vectors["displacement_vec"] = m["points"] - original["points"]
                scalars[cb] = np.linalg.norm(vectors["displacement_vec"], axis=1)
            populate_geo_from_mesh(geo, m["points"], m["faces"], scalars, vectors, color_by=cb)
            _stamp_scalar_legend(geo, scalars, cb)
        stamp_labels_meta(
            geo,
            banner=f"Pairwise Mapped {src.upper()} -> {dst.upper()} | {label} -> {target}",
            anchors=[{"text": f"Mapped {label}", "pos": bbox_top_anchor(m["points"]), "color": [0.95, 0.95, 0.95]}],
        )
        return True

    # Live Morph (view == "morph")
    color_mode = "displacement_mm"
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

    if morph_mode == "arap":
        if meta.get("exported_morph_mode") != "arap" or len(morph_frames) < 2:
            raise hou.NodeError("This run has no verified ARAP frames. Choose Linear or run again with ARAP and Export Morph enabled.")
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
        _stamp_scalar_legend(geo, scalars, cb)
        stamp_labels_meta(
            geo,
            banner=f"Pairwise ARAP Morph | {lbl_a} -> {lbl_b} | t = {t:.2f}",
            anchors=[{"text": f"{lbl_a} -> {lbl_b} (t={t:.2f})", "pos": bbox_top_anchor(pts), "color": [0.95, 0.95, 0.95]}],
        )
        return True

    # Instant Linear Morph between original Mesh A and Mapped A (-> B)
    orig_a = _cached_mesh(node, "orig_a", meta.get("path_a", ""))
    map_a = _cached_mesh(node, "mapped_a", mapped_a_path)
    if map_a is None:
        return False
    if orig_a is None or len(orig_a["points"]) != len(map_a["points"]):
        raise hou.NodeError("Linear morph requires the original OBJ or VTK Mesh A with matching point count.")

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
    if meta.get("parts"):
        stamp_multipart_prim_groups(geo, meta["parts"])
    _stamp_scalar_legend(geo, scalars, cb)
    stamp_labels_meta(
        geo,
        banner=f"Pairwise Linear Morph | {lbl_a} -> {lbl_b} | t = {t:.2f}",
        anchors=[{"text": f"{lbl_a} -> {lbl_b} (t={t:.2f})", "pos": bbox_top_anchor(Xt), "color": [0.95, 0.95, 0.95]}],
    )
    return True


def _cook_curve_pairwise(node, geo, out_dir, view, color_mode):
    """Viewport cook for Pairwise 2D/3D Elastic SRVF Curve Matching."""
    ca = _cached_json(node, "curve_a", os.path.join(out_dir, "curve_a.json"))
    cm = _cached_json(node, "curve_a_mapped", os.path.join(out_dir, "curve_a_mapped.json"))
    cb_data = _cached_json(node, "curve_b", os.path.join(out_dir, "curve_b.json"))
    if ca is None or cm is None:
        return False

    curves = cm.get("curves", ca.get("curves", []))
    col_key = color_mode if color_mode != "none" else None

    if view == "mapped_a":
        pts = np.asarray(cm["points"], dtype=np.float64)
        sc = {k: np.asarray(v, dtype=np.float64) for k, v in cm.get("scalars", {}).items()}
        populate_geo_from_curves(geo, pts, curves, scalars=sc, color_by=col_key)
        _stamp_scalar_legend(geo, sc, col_key)
        stamp_labels_meta(geo, banner="Curve Pairwise | Mapped Curve A")
        return True

    if view == "mapped_b" and cb_data is not None:
        pts = np.asarray(cb_data["points"], dtype=np.float64)
        sc = {k: np.asarray(v, dtype=np.float64) for k, v in cb_data.get("scalars", {}).items()}
        populate_geo_from_curves(geo, pts, cb_data.get("curves", curves), scalars=sc, color_by=None)
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Curve Pairwise | Curve B")
        return True

    morph_frames = sorted(glob.glob(os.path.join(out_dir, "morph", "morph_*.json")))
    n_frames = len(morph_frames) if len(morph_frames) >= 2 else max(2, int(node.evalParm("morph_frames")))
    driver_parm = node.parm("morph_driver")
    use_timeline = (driver_parm is not None and driver_parm.evalAsString() == "timeline")
    if use_timeline:
        start_f = float(node.evalParm("morph_start_frame")) if node.parm("morph_start_frame") else 1.0
        t = float(np.clip((float(hou.frame()) - start_f) / max(1.0, float(n_frames - 1)), 0.0, 1.0))
    else:
        t = float(np.clip(node.evalParm("morph_t"), 0.0, 1.0))

    X0 = np.asarray(ca["points"], dtype=np.float64)
    X1 = np.asarray(cm["points"], dtype=np.float64)
    if node.evalParm("morph_procrustes"):
        X1 = _procrustes_align_np(X1, X0, allow_scale=bool(node.evalParm("morph_align_scale")))
    Xt = (1.0 - t) * X0 + t * X1
    disp_vec = Xt - X0
    disp_mag = np.linalg.norm(disp_vec, axis=1)
    sc = {k: np.asarray(v, dtype=np.float64) for k, v in cm.get("scalars", {}).items()}
    sc["displacement_mm"] = disp_mag
    populate_geo_from_curves(geo, Xt, curves, scalars=sc, vectors={"displacement_vec": disp_vec}, color_by=col_key)
    _stamp_scalar_legend(geo, sc, col_key)
    stamp_labels_meta(geo, banner=f"Curve Pairwise Morph | t = {t:.2f}")
    return True


def _cook_curve_atlas(node, geo, atlas_dir, view, color_mode):
    """Viewport cook for 2D/3D Elastic SRVF Curve Atlas & PCA SSM."""
    tmpl = _cached_json(node, "curve_atlas_template", os.path.join(atlas_dir, "atlas_template.json"))
    if tmpl is None:
        return False
    curves = tmpl.get("curves", [])
    tmpl_pts = np.asarray(tmpl["points"], dtype=np.float64)
    scalars = {k: np.asarray(v, dtype=np.float64) for k, v in tmpl.get("scalars", {}).items()}
    col_key = color_mode if color_mode != "none" else None
    ssm = _cached_ssm(node, atlas_dir)

    if view == "template" or ssm is None:
        populate_geo_from_curves(geo, tmpl_pts, curves, scalars=scalars, color_by=col_key)
        _stamp_scalar_legend(geo, scalars, col_key)
        stamp_labels_meta(geo, banner="Curve Atlas | Fréchet Mean Template")
        return True

    if view == "subject_morph":
        subj_files = sorted(glob.glob(os.path.join(atlas_dir, "subjects", "*_resampled.json")))
        if not subj_files:
            populate_geo_from_curves(geo, tmpl_pts, curves, scalars=scalars, color_by=col_key)
            _stamp_scalar_legend(geo, scalars, col_key)
            stamp_labels_meta(geo, banner="Curve Atlas | Fréchet Mean Template")
            return True
        idx = _resolve_atlas_subject_idx(node, len(subj_files))
        sdata = _cached_json(node, f"curve_subj_{idx}", subj_files[idx])
        if sdata is None:
            populate_geo_from_curves(geo, tmpl_pts, curves, scalars=scalars, color_by=col_key)
            _stamp_scalar_legend(geo, scalars, col_key)
            stamp_labels_meta(geo, banner="Curve Atlas | Fréchet Mean Template")
            return True
        t = float(np.clip(node.evalParm("atlas_morph_t"), 0.0, 1.0))
        X1 = np.asarray(sdata["points"], dtype=np.float64)
        Xt = (1.0 - t) * tmpl_pts + t * X1 if len(X1) == len(tmpl_pts) else X1
        dvec = Xt - tmpl_pts
        scalars["mode_displacement_mm"] = np.linalg.norm(dvec, axis=1)
        populate_geo_from_curves(geo, Xt, curves, scalars=scalars, vectors={"mode_displacement_vec": dvec}, color_by=col_key)
        _set_detail(geo, "atlas_subject_idx", int(idx))
        sname = _short_label(os.path.basename(subj_files[idx]).replace("_resampled.json", ""), _show_filenames(node))
        _stamp_scalar_legend(geo, scalars, col_key)
        stamp_labels_meta(geo, banner=f"Curve Atlas | Mean <-> [{idx}] {sname} | t = {t:.2f}")
        return True

    # Live PCA Mode Explorer (view == "pca" or fallback)
    mean_pts = ssm["meanShape"]
    n_modes = int(ssm["nModes"])
    pts = mean_pts.copy()
    active_pcs = []
    for k in range(1, 7):
        if k > n_modes:
            break
        sd_val = float(node.evalParm(f"pca_mode_{k}"))
        if abs(sd_val) > 1e-9:
            pts += (sd_val * float(ssm["stdDevs"][k - 1])) * ssm["modes"][k - 1]
            active_pcs.append(f"PC{k}={sd_val:+.1f}SD")
    dvec = pts - mean_pts
    scalars["pointwise_variance"] = ssm["pointwiseVariance"]
    scalars["rms_displacement_mm"] = ssm["pointwiseRmsDisp"]
    scalars["mode_displacement_mm"] = np.linalg.norm(dvec, axis=1)
    populate_geo_from_curves(geo, pts, curves, scalars=scalars, vectors={"mode_displacement_vec": dvec}, color_by=col_key)
    _set_detail(geo, "ssm_n_subjects", int(ssm["nSubjects"]))
    _set_detail(geo, "ssm_n_modes", n_modes)
    _stamp_scalar_legend(geo, scalars, col_key)
    pc_txt = ", ".join(active_pcs) if active_pcs else "Mean Shape (0 SD)"
    stamp_labels_meta(geo, banner=f"Curve PCA Explorer | {pc_txt}")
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


def _faces_as_tri_array(faces):
    """Ensure faces are an (F, 3) int32 ndarray (fan-triangulating polygons if needed)."""
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
        return faces.astype(np.int32, copy=False)
    tris = []
    if faces is not None:
        for f in faces:
            if len(f) == 3:
                tris.append((int(f[0]), int(f[1]), int(f[2])))
            elif len(f) > 3:
                p0 = int(f[0])
                for k in range(1, len(f) - 1):
                    tris.append((p0, int(f[k]), int(f[k + 1])))
    return np.asarray(tris, dtype=np.int32) if tris else np.zeros((0, 3), dtype=np.int32)


def _point_to_triangles_dist_mm(query_pts, tri_pts, tri_faces, k_cand=16):
    """Approximate surface distance using nearby triangle centroids and the nearest vertex."""
    P = np.asarray(query_pts, dtype=np.float64)
    V = np.asarray(tri_pts, dtype=np.float64)
    F = _faces_as_tri_array(tri_faces)
    n = len(P)
    if n == 0 or len(V) == 0:
        return np.zeros((n,), dtype=np.float64)
    if len(F) == 0:
        return _nearest_vertex_dist_mm(P, V)

    A_all = V[F[:, 0]]
    B_all = V[F[:, 1]]
    C_all = V[F[:, 2]]
    cent = (A_all + B_all + C_all) / 3.0
    k = min(int(k_cand), len(F))

    cand_idx = None
    try:
        from scipy.spatial import cKDTree
        _, ci = cKDTree(cent).query(P, k=k)
        cand_idx = ci[:, None] if k == 1 else np.asarray(ci, dtype=np.int32)
    except Exception:
        c_sq = np.sum(cent * cent, axis=1)[None, :]
        cand_idx = np.empty((n, k), dtype=np.int32)
        chunk_c = 256
        for s in range(0, n, chunk_c):
            e = min(n, s + chunk_c)
            pc = P[s:e]
            p_sq = np.sum(pc * pc, axis=1)[:, None]
            d2 = np.maximum(0.0, p_sq + c_sq - 2.0 * (pc @ cent.T))
            if k < len(F):
                cand_idx[s:e] = np.argpartition(d2, k - 1, axis=1)[:, :k]
            else:
                cand_idx[s:e] = np.arange(len(F), dtype=np.int32)[None, :]

    out_d2 = np.full((n,), np.inf, dtype=np.float64)
    chunk = 1024
    eps = 1e-18
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = cand_idx[s:e]          # (B, K)
        p = P[s:e, None, :]          # (B, 1, 3)
        a = A_all[idx]               # (B, K, 3)
        b = B_all[idx]
        c = C_all[idx]

        ab = b - a
        ac = c - a
        ap = p - a
        d1 = np.sum(ab * ap, axis=2)
        d2 = np.sum(ac * ap, axis=2)

        bp = p - b
        d3 = np.sum(ab * bp, axis=2)
        d4 = np.sum(ac * bp, axis=2)

        cp = p - c
        d5 = np.sum(ab * cp, axis=2)
        d6 = np.sum(ac * cp, axis=2)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Inside triangle fallback (region 7)
        denom_f = va + vb + vc
        denom_f = np.where(np.abs(denom_f) > eps, denom_f, 1.0)
        v_f = vb / denom_f
        w_f = vc / denom_f
        closest = a + ab * v_f[..., None] + ac * w_f[..., None]

        # Edge BC (region 6)
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        denom_bc = (d4 - d3) + (d5 - d6)
        w_bc = np.where(np.abs(denom_bc) > eps, (d4 - d3) / np.where(np.abs(denom_bc) > eps, denom_bc, 1.0), 0.0)
        closest = np.where(m_bc[..., None], b + (c - b) * w_bc[..., None], closest)

        # Edge AC (region 5)
        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        denom_ac = d2 - d6
        w_ac = np.where(np.abs(denom_ac) > eps, d2 / np.where(np.abs(denom_ac) > eps, denom_ac, 1.0), 0.0)
        closest = np.where(m_ac[..., None], a + ac * w_ac[..., None], closest)

        # Vertex C (region 4)
        m_c = (d6 >= 0.0) & (d5 <= d6)
        closest = np.where(m_c[..., None], c, closest)

        # Edge AB (region 3)
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        denom_ab = d1 - d3
        v_ab = np.where(np.abs(denom_ab) > eps, d1 / np.where(np.abs(denom_ab) > eps, denom_ab, 1.0), 0.0)
        closest = np.where(m_ab[..., None], a + ab * v_ab[..., None], closest)

        # Vertex B (region 2)
        m_b = (d3 >= 0.0) & (d4 <= d3)
        closest = np.where(m_b[..., None], b, closest)

        # Vertex A (region 1)
        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        closest = np.where(m_a[..., None], a, closest)

        diff = p - closest
        dist2 = np.sum(diff * diff, axis=2)
        out_d2[s:e] = np.min(dist2, axis=1)

    p2t = np.sqrt(np.maximum(0.0, out_d2))
    # Cap with nearest-vertex distance to guard against pathological long-triangle centroids
    v2v = _nearest_vertex_dist_mm(P, V)
    return np.minimum(p2t, v2v)


def _compute_local_distortion(tmpl_pts, def_pts, faces):
    """Compute exact per-face and area-weighted per-vertex area ratio, Symmetric Dirichlet, and flips."""
    T = np.asarray(tmpl_pts, dtype=np.float64)
    D = np.asarray(def_pts, dtype=np.float64)
    F = _faces_as_tri_array(faces)
    n_v = len(D)
    n_f = len(F)
    if n_f == 0 or len(T) != n_v:
        return {
            "log_area_ratio_v": np.zeros((n_v,), dtype=np.float64),
            "sym_dir_v": np.full((n_v,), 2.0, dtype=np.float64),
            "is_inverted_v": np.zeros((n_v,), dtype=np.float64),
            "log_area_ratio_f": np.zeros((n_f,), dtype=np.float64),
            "sym_dir_f": np.full((n_f,), 2.0, dtype=np.float64),
            "inv_face_mask": np.zeros((n_f,), dtype=bool),
        }

    e1 = T[F[:, 1]] - T[F[:, 0]]
    e2 = T[F[:, 2]] - T[F[:, 0]]
    f1 = D[F[:, 1]] - D[F[:, 0]]
    f2 = D[F[:, 2]] - D[F[:, 0]]

    nt = np.cross(e1, e2)
    nd = np.cross(f1, f2)
    a0 = 0.5 * np.linalg.norm(nt, axis=1)
    a1 = 0.5 * np.linalg.norm(nd, axis=1)

    eps = 1e-18
    safe_a0 = np.maximum(a0, eps)
    safe_a1 = np.maximum(a1, eps)
    area_ratio = np.clip(safe_a1 / safe_a0, 1e-6, 1e6)
    log_ar_f = np.log2(area_ratio)

    # Exact intrinsic 2D Jacobian in local orthonormal triangle frames
    u1 = np.maximum(np.linalg.norm(e1, axis=1), eps)
    u2x = np.sum(e2 * e1, axis=1) / u1
    u2y = np.maximum((2.0 * a0) / u1, eps)

    v1 = np.maximum(np.linalg.norm(f1, axis=1), eps)
    v2x = np.sum(f2 * f1, axis=1) / v1
    v2y = np.maximum((2.0 * a1) / v1, eps)

    j00 = v1 / u1
    j01 = (v2x - j00 * u2x) / u2y
    j11 = v2y / u2y

    frob2 = j00 * j00 + j01 * j01 + j11 * j11
    det2 = np.maximum((j00 * j11) ** 2, 1e-12)
    sd_f = np.clip(0.5 * frob2 * (1.0 + 1.0 / det2), 2.0, 1e4)

    # Detect local fold-overs: face normal opposes smooth deformed vertex-normal field or collapsed area
    v_norm = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(v_norm, F[:, 0], nd)
    np.add.at(v_norm, F[:, 1], nd)
    np.add.at(v_norm, F[:, 2], nd)
    vn_len = np.linalg.norm(v_norm, axis=1, keepdims=True)
    v_norm = np.where(vn_len > eps, v_norm / np.maximum(vn_len, eps), 0.0)
    f_vn = v_norm[F[:, 0]] + v_norm[F[:, 1]] + v_norm[F[:, 2]]
    inv_mask = (np.sum(nd * f_vn, axis=1) < 0.0) | (a1 < 1e-12 * safe_a0)

    # Area-weighted scatter to vertices
    w_sum = np.zeros((n_v,), dtype=np.float64)
    lar_v = np.zeros((n_v,), dtype=np.float64)
    sd_v = np.zeros((n_v,), dtype=np.float64)
    inv_v = np.zeros((n_v,), dtype=np.float64)
    for col in range(3):
        vi = F[:, col]
        np.add.at(w_sum, vi, safe_a0)
        np.add.at(lar_v, vi, safe_a0 * log_ar_f)
        np.add.at(sd_v, vi, safe_a0 * sd_f)
        np.add.at(inv_v, vi, inv_mask.astype(np.float64))

    safe_w = np.where(w_sum > eps, w_sum, 1.0)
    lar_v = np.where(w_sum > eps, lar_v / safe_w, 0.0)
    sd_v = np.where(w_sum > eps, sd_v / safe_w, 2.0)
    inv_v = (inv_v > 0.0).astype(np.float64)

    return {
        "log_area_ratio_v": lar_v,
        "sym_dir_v": sd_v,
        "is_inverted_v": inv_v,
        "log_area_ratio_f": log_ar_f,
        "sym_dir_f": sd_f,
        "inv_face_mask": inv_mask,
    }


def _template_pattern_rgb(tmpl_pts, mode="checkerboard", freq=8.0):
    """Evaluate procedural 3D checkerboard or iso-stripes on undeformed Atlas Template coordinates."""
    p = np.asarray(tmpl_pts, dtype=np.float64)
    if len(p) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    spans = hi - lo
    max_span = float(max(1e-12, np.max(spans)))
    u = (p - lo) / max_span
    f = float(max(0.5, freq))

    if mode == "stripes":
        major_axis = int(np.argmax(spans))
        band = np.floor(u[:, major_axis] * f).astype(np.int64) & 1
        c0 = np.array([0.10, 0.58, 0.72], dtype=np.float32)
        c1 = np.array([0.96, 0.88, 0.72], dtype=np.float32)
        return np.where(band[:, None] == 0, c0[None, :], c1[None, :]).astype(np.float32)

    # 3D checkerboard
    parity = (np.floor(u * f).astype(np.int64).sum(axis=1)) & 1
    c0 = np.array([0.15, 0.21, 0.30], dtype=np.float32)
    c1 = np.array([0.95, 0.92, 0.84], dtype=np.float32)
    return np.where(parity[:, None] == 0, c0[None, :], c1[None, :]).astype(np.float32)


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
        # Names can be disambiguated by the matcher. Retain manifest order
        # and prefer the current run's staged copy after moving a bundle.
        ordered = src_json.get("ordered", [])
        if 0 <= subj_idx < len(ordered) and isinstance(ordered[subj_idx], dict):
            p = ordered[subj_idx].get("path")
            if p:
                if os.path.basename(os.path.dirname(p)) == "cohort_inputs":
                    cand_paths.append(os.path.join(atlas_dir, "cohort_inputs", os.path.basename(p)))
                cand_paths.append(p)
        elif subj_name in src_json.get("by_name", {}):
            cand_paths.append(src_json["by_name"][subj_name])
    else:
        # Imported CLI bundles have no HDA input manifest. An explicitly
        # selected source directory may supply their original meshes.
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

    return None


def _get_subject_entries(node, atlas_dir):
    """Return ordered list of cohort subject entries {name, path, report}."""
    ssm = _cached_ssm(node, atlas_dir)
    return checked_subject_entries(atlas_dir, ssm) if ssm else []


def _resolve_atlas_subject_idx(node, n_subjects):
    """Resolve active subject index from either manual slider or Houdini timeline ($F)."""
    if n_subjects <= 0:
        return 0
    drv = node.parm("atlas_subject_driver")
    if drv is not None and drv.evalAsString() == "timeline":
        sf = int(node.evalParm("atlas_start_frame")) if node.parm("atlas_start_frame") else 1
        return int(np.clip(int(round(hou.frame())) - sf, 0, n_subjects - 1))
    return int(np.clip(node.evalParm("atlas_subject_idx"), 0, n_subjects - 1))


def _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, entry, idx, pca_k=None, require_original=True):
    """Compute & cache bidirectional point-to-triangle error, local distortion, and K-mode PCA recon."""
    def_path = entry["path"]
    deformed = _cached_mesh(node, f"qa_def_{idx}", def_path)
    if deformed is None:
        raise hou.NodeError(f"Missing resampled subject mesh: {def_path}")

    def_mtime = (_file_stamp(def_path), ssm["modelIdentity"]["sha256"],
                 _file_stamp(os.path.join(atlas_dir, "atlas_manifest.json")))
    cache_key = f"{node.path()}::qa_bundle::{idx}"
    c = _cache()
    cached = c.get(cache_key)
    if cached is not None and cached["path"] == def_path and cached["mtime"] == def_mtime:
        bundle = cached["data"]
    else:
        def_pts = deformed["points"]
        def_faces = _faces_as_tri_array(deformed["faces"])
        tmpl_pts = tmpl["points"]

        orig_mesh = _find_original_subject_mesh(node, atlas_dir, entry["name"], idx)
        sq_rep = entry["report"] if isinstance(entry["report"], dict) else {}
        xf = sq_rep.get("procrustesTransform")
        has_orig = bool(orig_mesh is not None and len(orig_mesh["points"]) > 0
                        and isinstance(xf, dict) and xf.get("rotation") and xf.get("translation"))
        orig_pts = None
        orig_faces = None
        if has_orig:
            orig_faces = _faces_as_tri_array(orig_mesh["faces"])
            orig_pts = _apply_procrustes_dict(orig_mesh["points"], xf)
            fwd_err = _point_to_triangles_dist_mm(def_pts, orig_pts, orig_faces)
            rev_err = _point_to_triangles_dist_mm(orig_pts, def_pts, def_faces)
        else:
            fwd_err = rev_err = None

        # A fixed registration template and the fitted PCA mean have
        # different coordinates. Local distortion still uses the former.
        if def_pts.shape != ssm["meanShape"].shape:
            raise hou.NodeError("Resampling and fitted mean have incompatible dimensions.")
        disp_from_mean = np.linalg.norm(def_pts - ssm["meanShape"], axis=1)
        dist = _compute_local_distortion(tmpl_pts, def_pts, def_faces)

        bundle = {
            "name": entry["name"],
            "idx": idx,
            "report": sq_rep,
            "def_pts": def_pts,
            "def_faces": def_faces,
            "orig_pts": orig_pts,
            "orig_faces": orig_faces,
            "has_orig": has_orig,
            "aligned_exact": has_orig,
            "fwd_err": fwd_err,
            "rev_err": rev_err,
            "disp_from_mean": disp_from_mean,
            "distortion": dist,
        }
        c[cache_key] = {"path": def_path, "mtime": def_mtime, "data": bundle}

    if require_original and not bundle["has_orig"]:
        raise hou.NodeError(
            f"Correspondence QA requires the original OBJ or VTK mesh and its alignment for {entry['name']}."
        )

    # Compute K-mode PCA reconstruction on the fly (instant linear combination)
    pca_recon_pts = None
    pca_residual_mm = np.zeros((len(bundle["def_pts"]),), dtype=np.float64)
    pca_k_used = 0
    pca_var_pct = 0.0
    if ssm is not None and ssm["nModes"] > 0 and idx < ssm["nSubjects"]:
        k_req = int(pca_k) if pca_k is not None else (
            int(node.evalParm("atlas_pca_k")) if node.parm("atlas_pca_k") else min(3, ssm["nModes"])
        )
        pca_k_used = int(np.clip(k_req, 0, ssm["nModes"]))
        recon = ssm["meanShape"].copy()
        if pca_k_used > 0:
            scores = ssm["pcScores"][idx, :pca_k_used]
            for m in range(pca_k_used):
                recon += float(scores[m]) * ssm["modes"][m]
        pca_recon_pts = recon
        if len(recon) == len(bundle["def_pts"]):
            pca_residual_mm = np.linalg.norm(recon - bundle["def_pts"], axis=1)
        if pca_k_used > 0 and len(ssm["cumulative"]) >= pca_k_used:
            pca_var_pct = float(ssm["cumulative"][pca_k_used - 1]) * 100.0

    out = dict(bundle)
    out["pca_recon_pts"] = pca_recon_pts
    out["pca_residual_mm"] = pca_residual_mm
    out["pca_k_used"] = pca_k_used
    out["pca_var_pct"] = pca_var_pct
    return out


def _append_mesh_part(
    geo, points, faces, part_name, colors=None, alpha=None, scalars=None,
    extra_prim_groups=None, prim_attrs=None,
):
    """Append a surface mesh into geo with primitive group, 'part' attribute, and optional tags."""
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

        if extra_prim_groups:
            for gname, mask in extra_prim_groups.items():
                if mask is None:
                    continue
                if isinstance(mask, bool):
                    if not mask:
                        continue
                    g2 = geo.findPrimGroup(gname) or geo.createPrimGroup(gname)
                    g2.add(new_prims)
                else:
                    idxs = np.flatnonzero(np.asarray(mask, dtype=bool))
                    if len(idxs) > 0:
                        g2 = geo.findPrimGroup(gname) or geo.createPrimGroup(gname)
                        g2.add([new_prims[int(k)] for k in idxs if int(k) < n_new_prims])

        if prim_attrs:
            for aname, aval in prim_attrs.items():
                if geo.findPrimAttrib(aname) is None:
                    if isinstance(aval, str):
                        geo.addAttrib(hou.attribType.Prim, aname, "")
                    elif isinstance(aval, int):
                        geo.addAttrib(hou.attribType.Prim, aname, 0)
                    else:
                        geo.addAttrib(hou.attribType.Prim, aname, 0.0)
                for pr in new_prims:
                    pr.setAttribValue(aname, aval)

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


def _qa_color_bounds(node):
    """Return (use_fixed, fixed_max) from Tab 4 Fixed Colorbar Scale controls."""
    sm = node.parm("atlas_qa_color_scale").evalAsString() if node.parm("atlas_qa_color_scale") else "auto"
    fmax = float(node.evalParm("atlas_qa_color_max")) if node.parm("atlas_qa_color_max") else 5.0
    return (sm == "fixed"), max(1e-4, fmax)


def _compute_qa_colors(node, bundle, tmpl_pts, color_mode):
    """Compute (tmpl_col, def_col, orig_col, vmin_used, vmax_used) for a QA bundle."""
    use_fixed, fixed_max = _qa_color_bounds(node)
    freq = float(node.evalParm("atlas_qa_pattern_freq")) if node.parm("atlas_qa_pattern_freq") else 8.0
    def_pts = bundle["def_pts"]
    has_orig = bundle["has_orig"]
    fwd_err = bundle["fwd_err"]
    rev_err = bundle["rev_err"]
    disp = bundle["disp_from_mean"]
    dist = bundle["distortion"]
    inv_v = dist["is_inverted_v"] > 0.5
    magenta = np.array([1.0, 0.0, 0.85], dtype=np.float32)

    vmin_u, vmax_u = 0.0, 0.0
    if color_mode == "distinct":
        def_col = np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.98, 0.48, 0.14], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    elif color_mode == "corr_rgb":
        corr = _template_corr_rgb(tmpl_pts)
        tmpl_col = corr
        def_col = corr if len(corr) == len(def_pts) else np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    elif color_mode in ("checkerboard", "stripes"):
        pat = _template_pattern_rgb(tmpl_pts, mode=color_mode, freq=freq)
        tmpl_col = pat
        def_col = pat if len(pat) == len(def_pts) else np.array([0.12, 0.78, 0.95], dtype=np.float32)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
    elif color_mode == "displacement_mm":
        vmin_u = 0.0
        vmax_u = fixed_max if use_fixed else (float(np.max(disp)) if len(disp) else 1.0)
        def_col = scalar_to_rgb(disp, vmin=vmin_u, vmax=vmax_u)
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    elif color_mode == "distortion_area":
        lar = dist["log_area_ratio_v"]
        vabs = fixed_max if use_fixed else None
        def_col = diverging_scalar_to_rgb(lar, vabs=vabs)
        if np.any(inv_v):
            def_col = def_col.copy()
            def_col[inv_v] = magenta
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(lar), 98.0)) if len(lar) else 1.0)
        vmin_u = -vmax_u
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.92, 0.92, 0.92], dtype=np.float32)
    elif color_mode == "distortion_sd":
        sd_excess = np.maximum(0.0, dist["sym_dir_v"] - 2.0)
        vmin_u = 0.0
        vmax_u = fixed_max if use_fixed else (float(np.percentile(sd_excess, 98.0)) if len(sd_excess) else 1.0)
        if vmax_u < 1e-6:
            vmax_u = float(np.max(sd_excess)) if len(sd_excess) else 1.0
        def_col = scalar_to_rgb(sd_excess, vmin=vmin_u, vmax=vmax_u)
        if np.any(inv_v):
            def_col = def_col.copy()
            def_col[inv_v] = magenta
        orig_col = np.array([0.82, 0.82, 0.82], dtype=np.float32)
        tmpl_col = np.array([0.65, 0.72, 0.80], dtype=np.float32)
    else:  # surface_error_mm (bidirectional point-to-triangle)
        vals = fwd_err if has_orig else disp
        vmin_u = 0.0
        if use_fixed:
            vmax_u = fixed_max
        else:
            vmax_u = float(np.max(vals)) if len(vals) else 1.0
            if has_orig and len(rev_err):
                vmax_u = max(vmax_u, float(np.max(rev_err)))
        def_col = scalar_to_rgb(vals, vmin=vmin_u, vmax=vmax_u)
        orig_col = (
            scalar_to_rgb(rev_err, vmin=vmin_u, vmax=vmax_u)
            if (has_orig and len(rev_err) == len(bundle["orig_pts"]))
            else np.array([0.82, 0.82, 0.82], dtype=np.float32)
        )
        tmpl_col = _template_corr_rgb(tmpl_pts)

    return tmpl_col, def_col, orig_col, vmin_u, vmax_u


def _stamp_subject_qa_details(geo, bundle, n_subjects, vmin_u=0.0, vmax_u=0.0):
    """Stamp all quantitative Correspondence QA detail attributes onto geo."""
    _set_detail(geo, "qa_subject_name", bundle["name"])
    _set_detail(geo, "qa_subject_idx", int(bundle["idx"]))
    _set_detail(geo, "qa_n_subjects", int(n_subjects))
    _set_detail(geo, "qa_has_original_subject", bool(bundle["has_orig"]))
    _set_detail(geo, "qa_aligned_exact", bool(bundle["aligned_exact"]))
    _set_detail(geo, "qa_color_vmin", float(vmin_u))
    _set_detail(geo, "qa_color_vmax", float(vmax_u))

    fwd = bundle["fwd_err"]
    rev = bundle["rev_err"]
    if bundle["has_orig"] and len(fwd) > 0:
        f_mean = float(np.mean(fwd))
        f_med = float(np.median(fwd))
        f_p95 = float(np.percentile(fwd, 95.0))
        f_max = float(np.max(fwd))
        _set_detail(geo, "qa_surface_err_mean_mm", f_mean)
        _set_detail(geo, "qa_surface_err_median_mm", f_med)
        _set_detail(geo, "qa_surface_err_p95_mm", f_p95)
        _set_detail(geo, "qa_surface_err_max_mm", f_max)
        if len(rev) > 0:
            r_mean = float(np.mean(rev))
            r_med = float(np.median(rev))
            r_p95 = float(np.percentile(rev, 95.0))
            r_max = float(np.max(rev))
            _set_detail(geo, "qa_rev_err_mean_mm", r_mean)
            _set_detail(geo, "qa_rev_err_median_mm", r_med)
            _set_detail(geo, "qa_rev_err_p95_mm", r_p95)
            _set_detail(geo, "qa_rev_err_max_mm", r_max)
            _set_detail(geo, "qa_sym_chamfer_mean_mm", 0.5 * (f_mean + r_mean))
            _set_detail(geo, "qa_sym_hausdorff_p95_mm", max(f_p95, r_p95))
            _set_detail(geo, "qa_sym_hausdorff_max_mm", max(f_max, r_max))

    dist = bundle["distortion"]
    if len(dist["log_area_ratio_f"]) > 0:
        _set_detail(geo, "qa_area_ratio_p95", float(np.percentile(np.abs(dist["log_area_ratio_f"]), 95.0)))
        _set_detail(geo, "qa_sym_dir_median", float(np.median(dist["sym_dir_f"])))
        _set_detail(geo, "qa_sym_dir_p95", float(np.percentile(dist["sym_dir_f"], 95.0)))
        _set_detail(geo, "qa_local_inverted_faces", int(np.sum(dist["inv_face_mask"])))

    sq_rep = bundle["report"]
    if sq_rep:
        _set_detail(geo, "qa_slices_unique", int(sq_rep.get("slicesUnique", 0)))
        _set_detail(geo, "qa_slices_total", int(sq_rep.get("slicesTotal", 0)))
        _set_detail(geo, "qa_missing", int(sq_rep.get("missing", 0)))
        _set_detail(geo, "qa_inverted_faces", int(sq_rep.get("invertedFaces", 0)))
        _set_detail(geo, "qa_total_faces", int(sq_rep.get("totalFaces", 0)))
        _set_detail(geo, "qa_sym_dirichlet", float(sq_rep.get("symDirichlet", 0.0)))
        _set_detail(geo, "qa_phi_exact", bool(sq_rep.get("phiExact", True)))
        qa_obj = sq_rep.get("qa", {}) if isinstance(sq_rep.get("qa"), dict) else {}
        _set_detail(geo, "qa_verdict", str(qa_obj.get("status", "UNKNOWN")))


def _stamp_qa_legend(geo, color_mode, vmin_u, vmax_u, has_template=False):
    if color_mode == "distinct":
        sw = [
            {"label": "Deformed Atlas", "color": [0.12, 0.78, 0.95]},
            {"label": "Original Subject", "color": [0.98, 0.48, 0.14]},
        ]
        if has_template:
            sw.insert(0, {"label": "Atlas Template", "color": [0.65, 0.72, 0.80]})
        stamp_legend_meta(geo, active=True, title="Correspondence QA", palette="categorical", swatches=sw)
    elif color_mode == "displacement_mm":
        stamp_legend_meta(geo, active=True, title="Deformation from Mean", units="mm", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    elif color_mode == "distortion_area":
        stamp_legend_meta(geo, active=True, title="Area Distortion", units="log2 ratio", vmin=vmin_u, vmax=vmax_u, palette="diverging")
    elif color_mode == "distortion_sd":
        stamp_legend_meta(geo, active=True, title="Shear / Fold-Over (SD-2)", units="", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    elif color_mode == "surface_error_mm":
        stamp_legend_meta(geo, active=True, title="Surface Error (P2T)", units="mm", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    else:
        stamp_legend_meta(geo, active=False)


def _cook_atlas_correspondence_qa(node, geo, atlas_dir, tmpl, ssm):
    """Build Correspondence QA view comparing Atlas Template, Deformed Atlas, and Original Subject."""
    subj_entries = _get_subject_entries(node, atlas_dir)
    if not subj_entries:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Atlas Template")
        return True

    display_mode = node.parm("atlas_qa_display").evalAsString() if node.parm("atlas_qa_display") else "overlay"
    color_mode = node.parm("atlas_qa_color").evalAsString() if node.parm("atlas_qa_color") else "surface_error_mm"
    subj_alpha = float(node.evalParm("atlas_qa_subject_alpha")) if node.parm("atlas_qa_subject_alpha") else 0.45
    show_fn = _show_filenames(node)
    tmpl_pts = tmpl["points"]
    tmpl_faces = _faces_as_tri_array(tmpl["faces"])

    # Enhancement #5: Cohort Contact-Sheet Grid (All Subjects)
    if display_mode == "contact_sheet":
        geo.clear()
        n = len(subj_entries)
        ncols = max(1, int(np.ceil(np.sqrt(float(n)))))
        span_x = float(max(1e-3, tmpl_pts[:, 0].max() - tmpl_pts[:, 0].min()))
        span_y = float(max(1e-3, tmpl_pts[:, 1].max() - tmpl_pts[:, 1].min()))
        dx = 1.25 * span_x
        dy = 1.25 * span_y
        all_means = []
        last_vmin, last_vmax = 0.0, 0.0
        anchors = []
        for i, ent in enumerate(subj_entries):
            b = _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, ent, i)
            if b is None:
                continue
            r = i // ncols
            c_idx = i % ncols
            offset = np.array([c_idx * dx, -r * dy, 0.0], dtype=np.float64)
            _, def_col, orig_col, vmin_u, vmax_u = _compute_qa_colors(node, b, tmpl_pts, color_mode)
            last_vmin, last_vmax = vmin_u, vmax_u
            dist = b["distortion"]
            def_scalars = {
                "surface_error_mm": b["fwd_err"],
                "displacement_mm": b["disp_from_mean"],
                "log_area_ratio": dist["log_area_ratio_v"],
                "sym_dirichlet": dist["sym_dir_v"],
                "is_inverted": dist["is_inverted_v"],
                "pca_residual_mm": b["pca_residual_mm"],
            }
            _append_mesh_part(
                geo, b["def_pts"] + offset, b["def_faces"], "deformed_atlas",
                colors=def_col, alpha=1.0, scalars=def_scalars,
                extra_prim_groups={f"subj_{i:02d}": True, "inverted_faces": dist["inv_face_mask"]},
                prim_attrs={"subject_name": b["name"], "subject_idx": int(i)},
            )
            if b["has_orig"] and subj_alpha > 0.02:
                o_col = np.array([0.82, 0.82, 0.82], dtype=np.float32) if color_mode == "surface_error_mm" else orig_col
                _append_mesh_part(
                    geo, b["orig_pts"] + offset, b["orig_faces"], "original_subject",
                    colors=o_col, alpha=subj_alpha,
                    scalars={"reverse_error_mm": b["rev_err"]},
                    extra_prim_groups={f"subj_{i:02d}": True},
                    prim_attrs={"subject_name": b["name"], "subject_idx": int(i)},
                )
            if b["has_orig"] and len(b["fwd_err"]):
                all_means.append(float(np.mean(b["fwd_err"])))
            slbl = _short_label(b["name"], show_fn, max_len=20)
            anchors.append({"text": f"[{i}] {slbl}", "pos": bbox_top_anchor(b["def_pts"] + offset), "color": [0.95, 0.95, 0.95]})

        _set_detail(geo, "qa_n_subjects", n)
        _set_detail(geo, "qa_contact_sheet_cols", ncols)
        _set_detail(geo, "qa_color_vmin", float(last_vmin))
        _set_detail(geo, "qa_color_vmax", float(last_vmax))
        if all_means:
            _set_detail(geo, "qa_cohort_mean_err_mm", float(np.mean(all_means)))
            _set_detail(geo, "qa_cohort_worst_subject_idx", int(np.argmax(all_means)))
        _stamp_qa_legend(geo, color_mode, last_vmin, last_vmax, has_template=False)
        mean_txt = f" | Cohort Mean Err: {np.mean(all_means):.2f} mm" if all_means else ""
        stamp_labels_meta(geo, banner=f"Cohort Contact Sheet | {n} subjects{mean_txt}", anchors=anchors)
        return True

    idx = _resolve_atlas_subject_idx(node, len(subj_entries))
    bundle = _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, subj_entries[idx], idx)
    if bundle is None:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Atlas Template")
        return True

    tmpl_col, def_col, orig_col, vmin_u, vmax_u = _compute_qa_colors(node, bundle, tmpl_pts, color_mode)
    dist = bundle["distortion"]
    def_scalars = {
        "surface_error_mm": bundle["fwd_err"],
        "displacement_mm": bundle["disp_from_mean"],
        "log_area_ratio": dist["log_area_ratio_v"],
        "sym_dirichlet": dist["sym_dir_v"],
        "is_inverted": dist["is_inverted_v"],
        "pca_residual_mm": bundle["pca_residual_mm"],
    }
    orig_scalars = {"reverse_error_mm": bundle["rev_err"]} if bundle["has_orig"] else None
    subj_lbl = _short_label(bundle["name"], show_fn)
    anchors = []

    geo.clear()
    if display_mode == "deformed_only":
        _append_mesh_part(
            geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
            colors=def_col, alpha=1.0, scalars=def_scalars,
            extra_prim_groups={"inverted_faces": dist["inv_face_mask"]},
        )
        anchors.append({"text": f"Deformed Atlas: {subj_lbl}", "pos": bbox_top_anchor(bundle["def_pts"]), "color": [0.95, 0.95, 0.95]})
    elif display_mode == "subject_only":
        if bundle["has_orig"]:
            _append_mesh_part(
                geo, bundle["orig_pts"], bundle["orig_faces"], "original_subject",
                colors=orig_col, alpha=1.0, scalars=orig_scalars,
            )
            anchors.append({"text": f"Original Subject: {subj_lbl}", "pos": bbox_top_anchor(bundle["orig_pts"]), "color": [0.98, 0.72, 0.35]})
        else:
            _append_mesh_part(
                geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
                colors=def_col, alpha=1.0, scalars=def_scalars,
                extra_prim_groups={"inverted_faces": dist["inv_face_mask"]},
            )
            anchors.append({"text": f"Deformed Atlas: {subj_lbl}", "pos": bbox_top_anchor(bundle["def_pts"]), "color": [0.95, 0.95, 0.95]})
    elif display_mode == "side_by_side":
        span_x = float(max(1e-3, tmpl_pts[:, 0].max() - tmpl_pts[:, 0].min()))
        step = np.array([1.2 * span_x, 0.0, 0.0], dtype=np.float64)
        _append_mesh_part(geo, tmpl_pts - step, tmpl_faces, "atlas_template", colors=tmpl_col, alpha=1.0)
        anchors.append({"text": "Atlas Template", "pos": bbox_top_anchor(tmpl_pts - step), "color": [0.80, 0.86, 0.94]})
        _append_mesh_part(
            geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
            colors=def_col, alpha=1.0, scalars=def_scalars,
            extra_prim_groups={"inverted_faces": dist["inv_face_mask"]},
        )
        anchors.append({"text": f"Deformed Atlas ({subj_lbl})", "pos": bbox_top_anchor(bundle["def_pts"]), "color": [0.40, 0.90, 1.0]})
        if bundle["has_orig"]:
            _append_mesh_part(
                geo, bundle["orig_pts"] + step, bundle["orig_faces"], "original_subject",
                colors=orig_col, alpha=1.0, scalars=orig_scalars,
            )
            anchors.append({"text": f"Original Subject ({subj_lbl})", "pos": bbox_top_anchor(bundle["orig_pts"] + step), "color": [1.0, 0.72, 0.35]})
    else:  # overlay
        _append_mesh_part(
            geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
            colors=def_col, alpha=1.0, scalars=def_scalars,
            extra_prim_groups={"inverted_faces": dist["inv_face_mask"]},
        )
        if bundle["has_orig"]:
            o_col = np.array([0.82, 0.82, 0.82], dtype=np.float32) if color_mode == "surface_error_mm" else orig_col
            _append_mesh_part(
                geo, bundle["orig_pts"], bundle["orig_faces"], "original_subject",
                colors=o_col, alpha=subj_alpha, scalars=orig_scalars,
            )
        anchors.append({"text": f"[{idx}] {subj_lbl} (Overlay)", "pos": bbox_top_anchor(bundle["def_pts"]), "color": [0.95, 0.95, 0.95]})

    _stamp_subject_qa_details(geo, bundle, len(subj_entries), vmin_u=vmin_u, vmax_u=vmax_u)
    _stamp_qa_legend(geo, color_mode, vmin_u, vmax_u, has_template=(display_mode == "side_by_side"))
    err_str = f" | Mean Err {float(np.mean(bundle['fwd_err'])):.2f} mm" if (bundle["has_orig"] and len(bundle["fwd_err"])) else ""
    stamp_labels_meta(geo, banner=f"Correspondence QA | [{idx}/{len(subj_entries) - 1}] {subj_lbl}{err_str}", anchors=anchors)
    return True


def _cook_atlas_pca_recon(node, geo, atlas_dir, tmpl, ssm):
    """Enhancement #7: Compare K-mode PCA reconstruction against full deformed atlas & subject."""
    subj_entries = _get_subject_entries(node, atlas_dir)
    if not subj_entries or ssm is None or ssm["nModes"] == 0:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        return True

    idx = _resolve_atlas_subject_idx(node, len(subj_entries))
    k_req = int(node.evalParm("atlas_pca_k")) if node.parm("atlas_pca_k") else min(3, ssm["nModes"])
    bundle = _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, subj_entries[idx], idx,
                                        pca_k=k_req, require_original=False)
    if bundle is None or bundle["pca_recon_pts"] is None:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        return True

    recon_pts = bundle["pca_recon_pts"]
    surface_scalars = {"surface_error_mm": bundle["fwd_err"]} if bundle["aligned_exact"] else None
    res_mm = bundle["pca_residual_mm"]
    use_fixed, fixed_max = _qa_color_bounds(node)
    vmin_u = 0.0
    vmax_u = fixed_max if use_fixed else (float(np.max(res_mm)) if len(res_mm) else 1.0)
    recon_col = scalar_to_rgb(res_mm, vmin=vmin_u, vmax=vmax_u)
    def_col = np.array([0.78, 0.82, 0.86], dtype=np.float32)
    orig_col = np.array([0.96, 0.56, 0.20], dtype=np.float32)

    layout = node.parm("atlas_pca_recon_layout").evalAsString() if node.parm("atlas_pca_recon_layout") else "overlay"
    subj_alpha = float(node.evalParm("atlas_qa_subject_alpha")) if node.parm("atlas_qa_subject_alpha") else 0.45
    tmpl_pts = tmpl["points"]
    subj_lbl = _short_label(bundle["name"], _show_filenames(node))
    k_used = int(bundle["pca_k_used"])
    anchors = []

    geo.clear()
    if layout == "recon_only":
        _append_mesh_part(
            geo, recon_pts, bundle["def_faces"], "pca_reconstruction",
            colors=recon_col, alpha=1.0, scalars={"pca_residual_mm": res_mm},
        )
        anchors.append({"text": f"PCA Recon (K={k_used})", "pos": bbox_top_anchor(recon_pts), "color": [0.95, 0.95, 0.95]})
    elif layout == "side_by_side":
        span_x = float(max(1e-3, tmpl_pts[:, 0].max() - tmpl_pts[:, 0].min()))
        step = np.array([1.2 * span_x, 0.0, 0.0], dtype=np.float64)
        _append_mesh_part(
            geo, recon_pts - step, bundle["def_faces"], "pca_reconstruction",
            colors=recon_col, alpha=1.0, scalars={"pca_residual_mm": res_mm},
        )
        anchors.append({"text": f"PCA Recon (K={k_used})", "pos": bbox_top_anchor(recon_pts - step), "color": [0.40, 0.90, 1.0]})
        _append_mesh_part(
            geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
            colors=def_col, alpha=1.0, scalars=surface_scalars,
        )
        anchors.append({"text": f"Deformed Atlas ({subj_lbl})", "pos": bbox_top_anchor(bundle["def_pts"]), "color": [0.85, 0.88, 0.92]})
        if bundle["has_orig"]:
            _append_mesh_part(
                geo, bundle["orig_pts"] + step, bundle["orig_faces"], "original_subject",
                colors=orig_col, alpha=1.0, scalars={"reverse_error_mm": bundle["rev_err"]},
            )
            anchors.append({"text": f"Original Subject ({subj_lbl})", "pos": bbox_top_anchor(bundle["orig_pts"] + step), "color": [1.0, 0.72, 0.35]})
    else:  # overlay
        _append_mesh_part(
            geo, recon_pts, bundle["def_faces"], "pca_reconstruction",
            colors=recon_col, alpha=1.0, scalars={"pca_residual_mm": res_mm},
        )
        _append_mesh_part(
            geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
            colors=def_col, alpha=subj_alpha, scalars=surface_scalars,
        )
        anchors.append({"text": f"PCA Recon (K={k_used}) vs Deformed", "pos": bbox_top_anchor(recon_pts), "color": [0.95, 0.95, 0.95]})

    _stamp_subject_qa_details(geo, bundle, len(subj_entries), vmin_u=vmin_u, vmax_u=vmax_u)
    _set_detail(geo, "qa_pca_k", k_used)
    _set_detail(geo, "qa_pca_var_explained_pct", float(bundle["pca_var_pct"]))
    if len(res_mm) > 0:
        _set_detail(geo, "qa_pca_err_mean_mm", float(np.mean(res_mm)))
        _set_detail(geo, "qa_pca_err_median_mm", float(np.median(res_mm)))
        _set_detail(geo, "qa_pca_err_p95_mm", float(np.percentile(res_mm, 95.0)))
        _set_detail(geo, "qa_pca_err_max_mm", float(np.max(res_mm)))
    stamp_legend_meta(geo, active=True, title="PCA Recon Error", units="mm", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    mean_e = f" | Mean Err {float(np.mean(res_mm)):.2f} mm" if len(res_mm) else ""
    stamp_labels_meta(
        geo,
        banner=f"PCA Recon (K={k_used}, {float(bundle['pca_var_pct']):.1f}% var) | [{idx}] {subj_lbl}{mean_e}",
        anchors=anchors,
    )
    return True


def _cook_atlas_group_map(node, geo, tmpl):
    """Viewport Group Comparison Map (Difference, Signed Normal, FDR, T^2, Covariate Slope, Scalar Field)."""
    res = get_cached_group_stats(node)
    if res is None:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        _set_detail(geo, "gs_ready", False)
        return True

    v = res["vertex"]
    tmpl_pts = res["tmpl_points"]
    tmpl_faces = res["tmpl_faces"]
    layout = node.parm("gs_map_layout").evalAsString() if node.parm("gs_map_layout") else "mean_map"
    cmode = node.parm("gs_map_color").evalAsString() if node.parm("gs_map_color") else "signed_normal_mm"
    alpha_ov = float(node.evalParm("atlas_qa_subject_alpha")) if node.parm("atlas_qa_subject_alpha") else 0.45
    use_fixed, fixed_max = _qa_color_bounds(node)
    ss = res.get("scalar_stats")
    csl = res.get("cov_slope")

    if cmode == "mean_diff_mm":
        vmin_u, vmax_u = 0.0, (fixed_max if use_fixed else float(np.max(v["diff_mm"])) if len(v["diff_mm"]) else 1.0)
        map_col = scalar_to_rgb(v["diff_mm"], vmin=vmin_u, vmax=vmax_u)
    elif cmode == "vertex_t2":
        vmin_u, vmax_u = 0.0, (fixed_max if use_fixed else float(np.max(v["vertex_t2"])) if len(v["vertex_t2"]) else 1.0)
        map_col = scalar_to_rgb(v["vertex_t2"], vmin=vmin_u, vmax=vmax_u)
    elif cmode == "fdr_sig_mask":
        vabs = fixed_max if use_fixed else None
        base_col = diverging_scalar_to_rgb(v["signed_mm"], vabs=vabs)
        sig = v["vertex_sig"] > 0.5
        gray = np.array([0.72, 0.72, 0.72], dtype=np.float32)
        map_col = np.where(sig[:, None], base_col, gray[None, :]).astype(np.float32)
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(v["signed_mm"]), 98.0)) if len(v["signed_mm"]) else 1.0)
        vmin_u = -vmax_u
    elif cmode == "cov_slope_mm" and csl is not None:
        vabs = fixed_max if use_fixed else None
        map_col = diverging_scalar_to_rgb(csl["signed_slope_mm"], vabs=vabs)
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(csl["signed_slope_mm"]), 98.0)) if len(csl["signed_slope_mm"]) else 1.0)
        vmin_u = -vmax_u
    elif cmode == "scalar_field_diff" and ss is not None:
        vabs = fixed_max if use_fixed else None
        map_col = diverging_scalar_to_rgb(ss["diff_scalar"], vabs=vabs)
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(ss["diff_scalar"]), 98.0)) if len(ss["diff_scalar"]) else 1.0)
        vmin_u = -vmax_u
    elif cmode == "scalar_field_sig" and ss is not None:
        vabs = fixed_max if use_fixed else None
        base_col = diverging_scalar_to_rgb(ss["diff_scalar"], vabs=vabs)
        sig = ss["vertex_sig"] > 0.5
        gray = np.array([0.72, 0.72, 0.72], dtype=np.float32)
        map_col = np.where(sig[:, None], base_col, gray[None, :]).astype(np.float32)
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(ss["diff_scalar"]), 98.0)) if len(ss["diff_scalar"]) else 1.0)
        vmin_u = -vmax_u
    else:  # signed_normal_mm
        vabs = fixed_max if use_fixed else None
        map_col = diverging_scalar_to_rgb(v["signed_mm"], vabs=vabs)
        vmax_u = float(vabs) if vabs is not None else (float(np.percentile(np.abs(v["signed_mm"]), 98.0)) if len(v["signed_mm"]) else 1.0)
        vmin_u = -vmax_u

    v_scalars = {
        "group_diff_mm": v["diff_mm"],
        "group_signed_mm": v["signed_mm"],
        "vertex_t2": v["vertex_t2"],
        "vertex_p_raw": v["vertex_p_raw"],
        "vertex_p_fdr": v["vertex_p_fdr"],
        "vertex_sig": v["vertex_sig"],
    }
    if v["vertex_p_fwer"] is not None:
        v_scalars["vertex_p_fwer"] = v["vertex_p_fwer"]
    if csl is not None:
        v_scalars["cov_signed_slope_mm"] = csl["signed_slope_mm"]
        v_scalars["cov_slope_p_fdr"] = csl["vertex_p_fdr"]
    if ss is not None:
        v_scalars[f"{ss['field_name']}_diff"] = ss["diff_scalar"]
        v_scalars[f"{ss['field_name']}_p_fdr"] = ss["vertex_p_fdr"]
        v_scalars[f"{ss['field_name']}_sig"] = ss["vertex_sig"]

    col_a = np.array([0.16, 0.68, 0.92], dtype=np.float32)
    col_b = np.array([0.96, 0.48, 0.16], dtype=np.float32)

    la = str(res["level_a"])
    lb = str(res["level_b"])
    anchors = []
    geo.clear()
    if layout == "side_by_side":
        span_x = float(max(1e-3, tmpl_pts[:, 0].max() - tmpl_pts[:, 0].min()))
        step = np.array([1.2 * span_x, 0.0, 0.0], dtype=np.float64)
        _append_mesh_part(geo, v["mean_a"] - step, tmpl_faces, "level_a_mean", colors=col_a, alpha=1.0)
        anchors.append({"text": f"Mean: {la}", "pos": bbox_top_anchor(v["mean_a"] - step), "color": [0.35, 0.78, 0.98]})
        _append_mesh_part(geo, tmpl_pts, tmpl_faces, "group_diff_map", colors=map_col, alpha=1.0, scalars=v_scalars)
        anchors.append({"text": "Group Diff Map", "pos": bbox_top_anchor(tmpl_pts), "color": [0.95, 0.95, 0.95]})
        _append_mesh_part(geo, v["mean_b"] + step, tmpl_faces, "level_b_mean", colors=col_b, alpha=1.0)
        anchors.append({"text": f"Mean: {lb}", "pos": bbox_top_anchor(v["mean_b"] + step), "color": [1.0, 0.65, 0.30]})
    elif layout == "overlay":
        _append_mesh_part(geo, v["mean_a"], tmpl_faces, "level_a_mean", colors=col_a, alpha=1.0, scalars=v_scalars)
        _append_mesh_part(geo, v["mean_b"], tmpl_faces, "level_b_mean", colors=col_b, alpha=alpha_ov)
        anchors.append({"text": f"Overlay: {la} vs {lb}", "pos": bbox_top_anchor(v["mean_a"]), "color": [0.95, 0.95, 0.95]})
    else:  # mean_map
        _append_mesh_part(geo, tmpl_pts, tmpl_faces, "group_diff_map", colors=map_col, alpha=1.0, scalars=v_scalars)
        anchors.append({"text": f"Group Map ({la} vs {lb})", "pos": bbox_top_anchor(tmpl_pts), "color": [0.95, 0.95, 0.95]})

    _set_detail(geo, "gs_ready", True)
    _set_detail(geo, "gs_level_a", la)
    _set_detail(geo, "gs_level_b", lb)
    _set_detail(geo, "gs_n_sig_fdr", int(v["n_sig_fdr"]))
    _set_detail(geo, "gs_pct_sig_fdr", float(v["pct_sig_fdr"]))
    _set_detail(geo, "gs_mean_diff_mm", float(np.mean(v["diff_mm"])) if len(v["diff_mm"]) else 0.0)
    _set_detail(geo, "gs_max_diff_mm", float(np.max(v["diff_mm"])) if len(v["diff_mm"]) else 0.0)
    _set_detail(geo, "gs_color_vmin", float(vmin_u))
    _set_detail(geo, "gs_color_vmax", float(vmax_u))
    for k_term, tinfo in res["proc_anova"]["terms"].items():
        safe_k = "".join(c if (c.isalnum() or c == "_") else "_" for c in k_term)
        _set_detail(geo, f"gs_anova_{safe_k}_p", float(tinfo["p_perm"]))
        _set_detail(geo, f"gs_anova_{safe_k}_r2", float(tinfo["r2"]))
    if res["lda"]["valid"]:
        _set_detail(geo, "gs_lda_loo_acc", float(res["lda"]["loo_acc"]))
        _set_detail(geo, "gs_lda_loo_auc", float(res["lda"]["loo_auc"]))
        _set_detail(geo, "gs_lda_p_perm", float(res["lda"]["p_perm"]))
    if csl is not None:
        _set_detail(geo, "gs_cov_name", csl["cov_name"])
        _set_detail(geo, "gs_cov_n_sig_fdr", int(csl["n_sig_fdr"]))
    if ss is not None:
        _set_detail(geo, "gs_scalar_field", ss["field_name"])
        _set_detail(geo, "gs_scalar_n_sig_fdr", int(ss["n_sig_fdr"]))

    if layout == "overlay":
        stamp_legend_meta(
            geo, active=True, title="Group Means", palette="categorical",
            swatches=[{"label": la, "color": [0.16, 0.68, 0.92]}, {"label": lb, "color": [0.96, 0.48, 0.16]}],
        )
    elif cmode == "mean_diff_mm":
        stamp_legend_meta(geo, active=True, title="Group Mean Diff", units="mm", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    elif cmode == "vertex_t2":
        stamp_legend_meta(geo, active=True, title="Vertex Hotelling T^2", units="", vmin=vmin_u, vmax=vmax_u, palette="sequential")
    elif cmode == "fdr_sig_mask":
        stamp_legend_meta(geo, active=True, title="Signed Diff (FDR Sig)", units="mm", vmin=vmin_u, vmax=vmax_u, palette="diverging")
    elif cmode == "cov_slope_mm" and csl is not None:
        stamp_legend_meta(geo, active=True, title=f"Slope: {csl['cov_name']}", units="mm/SD", vmin=vmin_u, vmax=vmax_u, palette="diverging")
    elif cmode in ("scalar_field_diff", "scalar_field_sig") and ss is not None:
        stamp_legend_meta(geo, active=True, title=f"{ss['field_name']} Diff", units="", vmin=vmin_u, vmax=vmax_u, palette="diverging")
    else:
        stamp_legend_meta(geo, active=True, title="Signed Normal Diff", units="mm", vmin=vmin_u, vmax=vmax_u, palette="diverging")
    stamp_labels_meta(geo, banner=f"Group Map | {la} vs {lb} | FDR Sig: {float(v['pct_sig_fdr']):.1f}%", anchors=anchors)
    return True


def _cook_atlas_group_morph(node, geo, tmpl):
    """Live morph between Level A and Level B, LDA Discriminant Axis, or Continuous Covariate Slope."""
    res = get_cached_group_stats(node)
    if res is None:
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
        _set_detail(geo, "gs_ready", False)
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Group Morph | Run Group Comparison first")
        return True

    v = res["vertex"]
    tmpl_pts = res["tmpl_points"]
    tmpl_faces = res["tmpl_faces"]
    mmode = node.parm("gs_morph_mode").evalAsString() if node.parm("gs_morph_mode") else "mean_diff"
    t = float(np.clip(node.evalParm("gs_morph_t"), 0.0, 1.0)) if node.parm("gs_morph_t") else 0.5
    exag = float(max(0.1, node.evalParm("gs_morph_exag"))) if node.parm("gs_morph_exag") else 1.0
    csl = res.get("cov_slope")

    if mmode == "cov_slope" and csl is not None:
        mid = tmpl_pts
        delta = 4.0 * csl["slope_per_sd"]
        pts = mid + ((t - 0.5) * exag) * delta
        disp_mm = np.linalg.norm(pts - mid, axis=1)
        vmax_m = max(1e-6, float(np.max(np.linalg.norm(0.5 * exag * delta, axis=1))))
        col = scalar_to_rgb(disp_mm, vmin=0.0, vmax=vmax_m)
        geo.clear()
        _append_mesh_part(
            geo, pts, tmpl_faces, "group_morph",
            colors=col, alpha=1.0,
            scalars={"group_morph_disp_mm": disp_mm, "cov_signed_slope_mm": csl["signed_slope_mm"], "cov_slope_p_fdr": csl["vertex_p_fdr"]},
        )
        _set_detail(geo, "gs_ready", True)
        _set_detail(geo, "gs_morph_mode", "cov_slope")
        _set_detail(geo, "gs_cov_name", csl["cov_name"])
        _set_detail(geo, "gs_morph_t", t)
        _set_detail(geo, "gs_morph_exag", exag)
        stamp_legend_meta(geo, active=True, title="Covariate Morph Disp", units="mm", vmin=0.0, vmax=vmax_m, palette="sequential")
        stamp_labels_meta(geo, banner=f"Group Morph ({csl['cov_name']}) | t={t:.2f} | {exag:.1f}x")
        return True

    mid = 0.5 * (v["mean_a"] + v["mean_b"])
    if mmode == "lda_axis" and res["lda"]["valid"] and res["lda"]["axis_3d"] is not None:
        delta = res["lda"]["axis_3d"]
    else:
        delta = v["diff_vec"]

    pts = mid + ((t - 0.5) * exag) * delta
    disp_mm = np.linalg.norm(pts - (mid - 0.5 * exag * delta), axis=1)
    vmax_m = max(1e-6, float(np.max(np.linalg.norm(exag * delta, axis=1))))
    col = scalar_to_rgb(disp_mm, vmin=0.0, vmax=vmax_m)

    geo.clear()
    _append_mesh_part(
        geo, pts, tmpl_faces, "group_morph",
        colors=col, alpha=1.0,
        scalars={"group_morph_disp_mm": disp_mm, "group_signed_mm": v["signed_mm"], "vertex_p_fdr": v["vertex_p_fdr"]},
    )
    _set_detail(geo, "gs_ready", True)
    _set_detail(geo, "gs_level_a", res["level_a"])
    _set_detail(geo, "gs_level_b", res["level_b"])
    _set_detail(geo, "gs_morph_mode", mmode)
    _set_detail(geo, "gs_morph_t", t)
    _set_detail(geo, "gs_morph_exag", exag)
    stamp_legend_meta(geo, active=True, title="Group Morph Disp", units="mm", vmin=0.0, vmax=vmax_m, palette="sequential")
    ax_lbl = "LDA Axis" if mmode == "lda_axis" else "Mean Diff"
    stamp_labels_meta(geo, banner=f"Group Morph ({ax_lbl}) | {res['level_a']} -> {res['level_b']} | t={t:.2f} | {exag:.1f}x")
    return True


def _cook_atlas(node, geo):
    view = node.parm("atlas_view").evalAsString()
    color_mode = node.parm("atlas_color").evalAsString()

    if view == "inputs":
        geo.clear()
        for inp in node.inputs():
            if inp is not None and inp.geometry() is not None:
                geo.merge(inp.geometry())
        _append_atlas_landmark_overlay(geo, node, view="inputs")
        stamp_legend_meta(geo, active=False)
        stamp_labels_meta(geo, banner="Atlas | Wired Cohort Inputs")
        return True

    atlas_dir = _atlas_dir_for_node(node)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    tmpl = _cached_mesh(node, "atlas_template", tmpl_path)
    if tmpl is None:
        curve_tmpl_path = os.path.join(atlas_dir, "atlas_template.json")
        if os.path.isfile(curve_tmpl_path):
            return _cook_curve_atlas(node, geo, atlas_dir, view, color_mode)
        return False

    ssm = _cached_ssm(node, atlas_dir)

    if ssm is None:
        raise hou.NodeError("Missing fitted model. Choose a complete atlas run.")

    if view == "correspondence_qa":
        return _cook_atlas_correspondence_qa(node, geo, atlas_dir, tmpl, ssm)

    if view == "pca_recon":
        return _cook_atlas_pca_recon(node, geo, atlas_dir, tmpl, ssm)

    if view == "group_map":
        return _cook_atlas_group_map(node, geo, tmpl)

    if view == "group_morph":
        return _cook_atlas_group_morph(node, geo, tmpl)

    scalars = dict(tmpl["scalars"])
    vectors = dict(tmpl["vectors"])

    joint_meta = _cached_json(node, "joint_ssm_model", os.path.join(atlas_dir, "joint_ssm_model.json"))
    parts_meta = joint_meta.get("parts") if isinstance(joint_meta, dict) else None

    if view == "template":
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], scalars, vectors, color_by=cb)
        if parts_meta:
            stamp_multipart_prim_groups(geo, parts_meta)
        _append_atlas_landmark_overlay(geo, node, atlas_dir=atlas_dir, pts_override=tmpl["points"], view="template")
        _stamp_scalar_legend(geo, scalars, cb)
        title = "Fixed Registration Template" if ssm["registrationReport"].get("fixedTemplate") else "Atlas Template"
        stamp_labels_meta(geo, banner="Atlas | " + title,
                          anchors=[{"text": title, "pos": bbox_top_anchor(tmpl["points"]), "color": [0.95, 0.95, 0.95]}])
        return True

    if view == "subject_morph":
        subj_entries = checked_subject_entries(atlas_dir, ssm)
        if not subj_entries:
            raise hou.NodeError("No resampled atlas subjects.")
        idx = _resolve_atlas_subject_idx(node, len(subj_entries))
        subj_mesh = _cached_mesh(node, f"subj_{idx}", subj_entries[idx]["path"])
        if subj_mesh is None:
            raise hou.NodeError("Missing resampled atlas subject.")
        t = float(np.clip(node.evalParm("atlas_morph_t"), 0.0, 1.0))
        X0 = ssm["meanShape"]
        X1 = subj_mesh["points"]
        if X0.shape != X1.shape:
            raise hou.NodeError("Resampling and fitted mean have incompatible dimensions.")
        Xt = (1.0 - t) * X0 + t * X1
        dvec = Xt - X0
        scalars["mode_displacement_mm"] = np.linalg.norm(dvec, axis=1)
        vectors["mode_displacement_vec"] = dvec
        cb = color_mode if color_mode != "none" else None
        populate_geo_from_mesh(geo, Xt, tmpl["faces"], scalars, vectors, color_by=cb)
        if parts_meta:
            stamp_multipart_prim_groups(geo, parts_meta)
        _set_detail(geo, "atlas_subject_name", subj_entries[idx]["name"])
        _set_detail(geo, "atlas_subject_idx", int(idx))
        slbl = _short_label(subj_entries[idx]["name"], _show_filenames(node))
        _stamp_scalar_legend(geo, scalars, cb)
        stamp_labels_meta(
            geo,
            banner=f"Mean <-> Subject [{idx}] {slbl} | t = {t:.2f}",
            anchors=[{"text": f"Mean -> {slbl} (t={t:.2f})", "pos": bbox_top_anchor(Xt), "color": [0.95, 0.95, 0.95]}],
        )
        return True

    # Live PCA Mode Explorer (view == "pca")
    mean_pts = ssm["meanShape"]
    n_modes = ssm["nModes"]
    pts = mean_pts.copy()
    active_pcs = []
    for k in range(1, 7):
        if k > n_modes:
            break
        sd_val = float(node.evalParm(f"pca_mode_{k}"))
        if abs(sd_val) > 1e-9:
            pts += (sd_val * float(ssm["stdDevs"][k - 1])) * ssm["modes"][k - 1]
            active_pcs.append(f"PC{k}={sd_val:+.1f}SD")

    dvec = pts - mean_pts
    dmag = np.linalg.norm(dvec, axis=1)
    scalars["pointwise_variance"] = ssm["pointwiseVariance"]
    scalars["rms_displacement_mm"] = ssm["pointwiseRmsDisp"]
    scalars["mode_displacement_mm"] = dmag
    vectors["mode_displacement_vec"] = dvec

    cb = color_mode if color_mode != "none" else None
    populate_geo_from_mesh(geo, pts, tmpl["faces"], scalars, vectors, color_by=cb)
    if parts_meta:
        stamp_multipart_prim_groups(geo, parts_meta)
    _append_atlas_landmark_overlay(geo, node, atlas_dir=atlas_dir, pts_override=pts, view="pca")

    # Stamp SSM summary detail attributes
    _set_detail(geo, "ssm_n_subjects", int(ssm["nSubjects"]))
    _set_detail(geo, "ssm_n_modes", int(n_modes))
    _stamp_scalar_legend(geo, scalars, cb)
    pc_txt = ", ".join(active_pcs) if active_pcs else "Mean Shape (0 SD)"
    stamp_labels_meta(
        geo,
        banner=f"PCA Explorer (N={int(ssm['nSubjects'])}) | {pc_txt}",
        anchors=[{"text": pc_txt, "pos": bbox_top_anchor(pts), "color": [0.95, 0.95, 0.95]}],
    )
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
    # The JSON report is the final publication marker for a projection.
    if not os.path.isfile(os.path.join(out_dir, f"{stem}_projection.json")):
        return False
    m = _cached_mesh(node, "projected", vtk_path)
    if m is None:
        return False

    color_by = "residual_mm" if node.evalParm("project_color_residual") else None
    populate_geo_from_mesh(geo, m["points"], m["faces"], m["scalars"], m["vectors"], color_by=color_by)

    extra_bits = []
    proj_json = os.path.join(out_dir, f"{stem}_projection.json")
    if os.path.isfile(proj_json):
        try:
            with open(proj_json, "r", encoding="utf-8") as jf:
                pdata = json.load(jf)
            for key in ("meanResidualMM", "medianResidualMM", "p95ResidualMM", "maxResidualMM", "mahalanobisDist"):
                if key in pdata:
                    _set_detail(geo, key, float(pdata[key]))
            if "meanResidualMM" in pdata:
                extra_bits.append(f"Mean Res {float(pdata['meanResidualMM']):.2f} mm")
            if "mahalanobisDist" in pdata:
                extra_bits.append(f"Mahal {float(pdata['mahalanobisDist']):.2f}")
            # Auto-score against saved group_classifier.json if present in atlas_dir
            atlas_d = meta.get("atlas_dir", "") or _atlas_dir_for_node(node)
            cls_path = os.path.join(atlas_d, "group_stats_export", "group_classifier.json") if atlas_d else ""
            scores = checked_projection_scores(pdata)
            if cls_path and os.path.isfile(cls_path) and isinstance(scores, list) and scores:
                cls_res = score_projected_subject(
                    scores, load_group_classifier(cls_path), model_identity=pdata["modelIdentity"]
                )
                if cls_res is not None:
                    pred = cls_res["predicted_class"]
                    _set_detail(geo, "cls_predicted_class", str(pred))
                    _set_detail(geo, "cls_lda_score", float(cls_res["lda_score"]))
                    _set_detail(geo, "cls_posterior_pred", float(cls_res["posterior"][pred]))
                    _set_detail(geo, "cls_mahal_d_a", float(cls_res["mahalanobis_d"][cls_res["level_a"]]))
                    _set_detail(geo, "cls_mahal_d_b", float(cls_res["mahalanobis_d"][cls_res["level_b"]]))
                    extra_bits.append(f"Class: {pred} ({100.0 * float(cls_res['posterior'][pred]):.0f}%)")
        except Exception as exc:
            raise hou.NodeError(f"Projection report or classification rejected: {exc}") from exc
    _stamp_scalar_legend(geo, m["scalars"], color_by)
    slbl = _short_label(stem, _show_filenames(node))
    b_tail = (" | " + " | ".join(extra_bits)) if extra_bits else ""
    stamp_labels_meta(
        geo,
        banner=f"Projection | {slbl}{b_tail}",
        anchors=[{"text": f"Projected: {slbl}", "pos": bbox_top_anchor(m["points"]), "color": [0.95, 0.95, 0.95]}],
    )
    return True


# ---------------------------------------------------------------------------
# Multi-Output Auxiliary Cook (Enhancement #9)
# ---------------------------------------------------------------------------

def cook_aux(node, geo, output_slot):
    """Populate auxiliary SOP outputs (1: Atlas Template, 2: Deformed Atlas, 3: Aligned Subject)."""
    geo.clear()
    mode = node.parm("mode").evalAsString()
    if not _show_surface_output(node, mode):
        geo.clear()
        return

    if mode == "atlas":
        atlas_dir = _atlas_dir_for_node(node)
        # A fresh node has no solver state. Verify a selected saved run
        # before any port, including the registration template, emits geometry.
        ssm = _cached_ssm(node, atlas_dir)
        if ssm is None:
            return
        tmpl = _cached_mesh(node, "atlas_template", os.path.join(atlas_dir, "atlas_template.vtk"))
        if tmpl is None:
            return
        if output_slot == 1:
            populate_geo_from_mesh(geo, tmpl["points"], tmpl["faces"], tmpl["scalars"], tmpl["vectors"])
            _set_detail(geo, "aux_output_role", "atlas_template")
            return

        subj_entries = checked_subject_entries(atlas_dir, ssm)
        if not subj_entries:
            return
        idx = _resolve_atlas_subject_idx(node, len(subj_entries))
        bundle = _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, subj_entries[idx], idx)
        if bundle is None:
            return

        if output_slot == 2:
            dist = bundle["distortion"]
            scalars = {
                "surface_error_mm": bundle["fwd_err"],
                "displacement_mm": bundle["disp_from_mean"],
                "log_area_ratio": dist["log_area_ratio_v"],
                "sym_dirichlet": dist["sym_dir_v"],
                "is_inverted": dist["is_inverted_v"],
                "pca_residual_mm": bundle["pca_residual_mm"],
            }
            _append_mesh_part(
                geo, bundle["def_pts"], bundle["def_faces"], "deformed_atlas",
                scalars=scalars,
                extra_prim_groups={"inverted_faces": dist["inv_face_mask"]},
            )
            _stamp_subject_qa_details(geo, bundle, len(subj_entries))
            _set_detail(geo, "aux_output_role", "deformed_atlas")
        elif output_slot == 3 and bundle["has_orig"]:
            _append_mesh_part(
                geo, bundle["orig_pts"], bundle["orig_faces"], "original_subject",
                scalars={"reverse_error_mm": bundle["rev_err"]},
            )
            _stamp_subject_qa_details(geo, bundle, len(subj_entries))
            _set_detail(geo, "aux_output_role", "aligned_original_subject")
        return

    if mode == "pairwise":
        inputs = node.inputs()
        if output_slot == 1 and len(inputs) > 0 and inputs[0] is not None and inputs[0].geometry() is not None:
            geo.merge(inputs[0].geometry())
            _set_detail(geo, "aux_output_role", "mesh_a")
        elif output_slot == 2:
            out_dir = _mode_output_dir(node, "pairwise")
            meta_path = os.path.join(out_dir, ".ims_run_meta.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                m = _cached_mesh(node, "mapped_a", _find_mapped_file(out_dir, meta.get("stem_a", "mesh_a")))
                if m is not None:
                    populate_geo_from_mesh(geo, m["points"], m["faces"], m["scalars"], m["vectors"])
                    _set_detail(geo, "aux_output_role", "mapped_a")
        elif output_slot == 3 and len(inputs) > 1 and inputs[1] is not None and inputs[1].geometry() is not None:
            geo.merge(inputs[1].geometry())
            _set_detail(geo, "aux_output_role", "mesh_b")


# ---------------------------------------------------------------------------
# Main cook entry called from PythonCook section
# ---------------------------------------------------------------------------

def cook(node, geo):
    configure_label_placement(node)
    mode = node.parm("mode").evalAsString()
    if not _show_surface_output(node, mode):
        geo.clear()
        return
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
    else:
        append_scene_overlays(node, geo)
