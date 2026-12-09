"""Subprocess runner, QA parser, and UI callbacks for ImplicitMinimalSurfaces SOP HDA.

Mirrors the fTetWild_PolyFEM background runner pattern (process registry,
event-loop poller, cancel, log viewer, result_version bump) and adds:
- Pairwise Matching, Cohort Atlas & SSM, and Out-of-Sample Projection CLI builders
- Multi-input SOP export (up to 64 wired subjects for Cohort Atlas)
- Landmark multiparm import/export (.pinned, .mrk.json, .fcsv)
- Topology pre-flight report
"""

import csv
import glob
import json
import os
import platform
import shlex
import shutil
import subprocess
import time
import numpy as np
import hou


DEFAULT_BINARY = (
    "/Users/stevenabramowitch/Downloads/deformetrica_alt/"
    "implicit-minimal-surfaces/build/bin/implicit-minimal-matcher"
)

_PROCS = {}          # node.path() -> dict(proc, start, log, mode, out_dir, metrics_json)
_CALLBACK_ON = [False]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _binary_path(node):
    p = node.evalParm("matcher_bin").strip()
    return os.path.expanduser(p) if p else DEFAULT_BINARY


def _work_dir(node):
    d = node.evalParm("work_dir").strip()
    if not d:
        hip_dir = os.path.dirname(hou.hipFile.path()) or os.path.expanduser("~")
        d = os.path.join(hip_dir, "ims_work", node.name())
    return os.path.abspath(os.path.expanduser(d))


def _mode_output_dir(node, mode=None):
    if mode is None:
        mode = node.parm("mode").evalAsString()
    base = _work_dir(node)
    if mode == "pairwise":
        return os.path.join(base, "pairwise_out")
    if mode == "atlas":
        return os.path.join(base, "atlas_out")
    return os.path.join(base, "projection_out")


def _log_path(node, mode=None):
    if mode is None:
        mode = node.parm("mode").evalAsString()
    return os.path.join(_work_dir(node), f"ims_{mode}.log")


def _set_parm_safe(node, name, value):
    try:
        p = node.parm(name)
        if p is not None:
            p.set(value)
    except hou.OperationFailed:
        pass


def _bump_result_version(node):
    try:
        p = node.parm("result_version")
        if p is not None:
            p.set(int(p.eval()) + 1)
    except hou.OperationFailed:
        pass


def _morph_frame_count(node):
    """Return the number of exported morph_*.vtk frames, or the morph_frames parm fallback."""
    out_dir = _mode_output_dir(node, "pairwise")
    frames = sorted(glob.glob(os.path.join(out_dir, "morph", "morph_*.vtk")))
    if len(frames) >= 2:
        return len(frames)
    try:
        return max(2, int(node.evalParm("morph_frames")))
    except Exception:
        return 11


def sync_playbar_to_morph(node, force=False):
    """Set Houdini's global and playback timeline range to match the pairwise morph frames."""
    if not force:
        p_upd = node.parm("update_playbar")
        if p_upd is not None and not p_upd.eval():
            return None
    if node.parm("mode").evalAsString() != "pairwise":
        return None
    n_frames = _morph_frame_count(node)
    start = int(node.evalParm("morph_start_frame")) if node.parm("morph_start_frame") else 1
    end = start + max(1, n_frames - 1)
    try:
        hou.playbar.setFrameRange(start, end)
        hou.playbar.setPlaybackRange(start, end)
        cur = hou.frame()
        if cur < start or cur > end:
            hou.setFrame(start)
    except Exception:
        pass
    return (start, end, n_frames)


def set_playbar_button(kwargs):
    node = kwargs["node"]
    res = sync_playbar_to_morph(node, force=True)
    if res is not None:
        start, end, n_frames = res
        _set_parm_safe(node, "status", f"Playbar set to frames {start}-{end} ({n_frames} morph frames).")


def _msg(text, severity=hou.severityType.Message):
    if hou.isUIAvailable():
        hou.ui.displayMessage(text, severity=severity)
    else:
        print(f"[IMS] {text}")


# ---------------------------------------------------------------------------
# Topology Pre-Flight
# ---------------------------------------------------------------------------

def check_topology(kwargs):
    node = kwargs["node"]
    inputs = node.inputs()
    lines = []
    if not inputs:
        lines.append("No SOP inputs wired.")
        _set_parm_safe(node, "topology_report", "\n".join(lines))
        return

    ref_genus = None
    ref_bnd = None
    mismatches = []
    for i, inp in enumerate(inputs):
        if inp is None:
            continue
        geo = inp.geometry()
        if geo is None:
            lines.append(f"Input {i} ({inp.name()}): <empty>")
            continue
        stats = analyze_geometry_topology(geo)
        lines.append(format_topology_line(f"In{i} [{inp.name()}]", stats))
        if ref_genus is None:
            ref_genus = stats["genus"]
            ref_bnd = stats["boundary_loops"]
        else:
            if stats["genus"] != ref_genus or stats["boundary_loops"] != ref_bnd:
                mismatches.append(f"In{i} (g={stats['genus']}, b={stats['boundary_loops']})")
        if stats["components"] > 1:
            lines.append(
                f"  -> Warning: {stats['components']} components "
                f"(enable Keep Largest Component if detached islands)."
            )

    if mismatches:
        lines.append(
            f"\nTOPOLOGY MISMATCH vs In0 (g={ref_genus}, b={ref_bnd}): "
            + ", ".join(mismatches)
        )
    elif ref_genus is not None:
        lines.append(f"\nOK: All wired inputs match (g={ref_genus}, b={ref_bnd}).")

    _set_parm_safe(node, "topology_report", "\n".join(lines))


def clean_topology_button(kwargs):
    """Run automated small-defect pre-cleaning (islands + small pinholes) on wired inputs."""
    node = kwargs["node"]
    inputs = [inp for inp in node.inputs() if inp is not None]
    if not inputs:
        _set_parm_safe(node, "topology_report", "No SOP inputs wired to clean.")
        return
    max_diam = float(node.evalParm("topo_max_hole_diam")) if node.parm("topo_max_hole_diam") else 0.0
    drop_isl = bool(node.evalParm("topo_drop_islands")) if node.parm("topo_drop_islands") else True
    out_dir = os.path.join(_work_dir(node), "cleaned_inputs")
    os.makedirs(out_dir, exist_ok=True)

    lines = [f"Small-Defect Pre-Cleaning (drop_islands={drop_isl}, max_hole_diam={max_diam:g}):"]
    for i, inp in enumerate(inputs):
        m = _mesh_from_hou_geo(inp.geometry())
        if m is None or len(m["points"]) == 0:
            lines.append(f"  In{i} [{inp.name()}]: <empty>")
            continue
        res = clean_mesh_small_defects_np(m["points"], m["faces"], drop_islands=drop_isl, max_hole_diam=max_diam)
        b_st, a_st = res["before"], res["after"]
        safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in inp.name())
        out_vtk = os.path.join(out_dir, f"{i:02d}_{safe}_cleaned.vtk")
        write_vtk_polydata(out_vtk, res["points"], res["faces"], title=f"Cleaned {inp.name()}")
        lines.append(
            f"  In{i} [{inp.name()}]: "
            f"BEFORE(V={b_st['V']},F={b_st['F']},c={b_st['components']},g={b_st['genus']},b={b_st['boundary_loops']}) -> "
            f"AFTER(V={a_st['V']},F={a_st['F']},c={a_st['components']},g={a_st['genus']},b={a_st['boundary_loops']}) "
            f"[islands-{res['islands_removed']}, holes_capped={res['holes_capped']}]"
        )
    lines.append(f"Saved cleaned VTK meshes -> {out_dir}")
    _set_parm_safe(node, "topology_report", "\n".join(lines))
    _set_parm_safe(node, "status", f"Cleaned {len(inputs)} input mesh(es) -> cleaned_inputs/")


# ---------------------------------------------------------------------------
# Landmark multiparm helpers & Slicer I/O callbacks
# ---------------------------------------------------------------------------

def _collect_multiparm_landmarks(node, geo_a, geo_b):
    """Return (lists_a, lists_b, labels, is_any_curve) from num_landmarks multiparm."""
    n = int(node.evalParm("num_landmarks"))
    n_a = len(geo_a.points()) if geo_a is not None else 0
    n_b = len(geo_b.points()) if geo_b is not None else 0
    lists_a, lists_b, labels = [], [], []
    for i in range(1, n + 1):
        sa = node.evalParm(f"lm_a{i}").strip()
        sb = node.evalParm(f"lm_b{i}").strip()
        if not sa or not sb:
            continue
        ia = parse_point_selection_string(sa, n_a)
        ib = parse_point_selection_string(sb, n_b)
        if not ia or not ib:
            continue
        lbl = node.evalParm(f"lm_label{i}").strip() or f"L-{i}"
        lists_a.append(ia)
        lists_b.append(ib)
        labels.append(lbl)
    return lists_a, lists_b, labels


def import_landmarks(kwargs):
    node = kwargs["node"]
    path_a = node.evalParm("lm_file_a").strip()
    path_b = node.evalParm("lm_file_b").strip()
    if not path_a or not path_b:
        _msg("Set both Landmark File A and Landmark File B before importing.",
             hou.severityType.Warning)
        return
    if not os.path.isfile(path_a) or not os.path.isfile(path_b):
        _msg("One or both landmark files do not exist on disk.", hou.severityType.Error)
        return

    inputs = node.inputs()
    if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
        _msg("Wire Input 0 (Mesh A) and Input 1 (Mesh B) before importing landmarks.",
             hou.severityType.Warning)
        return

    rows_a = read_landmarks_to_indices(path_a, inputs[0].geometry())
    rows_b = read_landmarks_to_indices(path_b, inputs[1].geometry())
    count = min(len(rows_a), len(rows_b))
    node.parm("num_landmarks").set(count)
    for i in range(count):
        lbl_a, idxs_a, mtype_a = rows_a[i]
        _lbl_b, idxs_b, _mtype_b = rows_b[i]
        k = i + 1
        node.parm(f"lm_label{k}").set(lbl_a)
        node.parm(f"lm_type{k}").set("curve" if (len(idxs_a) > 1 or mtype_a.lower() != "fiducial") else "point")
        node.parm(f"lm_a{k}").set(" ".join(str(x) for x in idxs_a))
        node.parm(f"lm_b{k}").set(" ".join(str(x) for x in idxs_b))
    _set_parm_safe(node, "status", f"Imported {count} landmark(s) into multiparm.")


def export_landmarks(kwargs):
    node = kwargs["node"]
    inputs = node.inputs()
    if len(inputs) < 2 or inputs[0] is None or inputs[1] is None:
        _msg("Wire Input 0 (Mesh A) and Input 1 (Mesh B) to export landmarks.",
             hou.severityType.Warning)
        return
    geo_a = inputs[0].geometry()
    geo_b = inputs[1].geometry()
    lists_a, lists_b, labels = _collect_multiparm_landmarks(node, geo_a, geo_b)
    if not lists_a:
        _msg("No valid paired landmarks to export.", hou.severityType.Warning)
        return

    out_dir = _work_dir(node)
    os.makedirs(out_dir, exist_ok=True)
    fmt = node.parm("lm_export_fmt").evalAsString()
    if fmt == "pinned":
        pa = os.path.join(out_dir, "landmarks_a.pinned")
        pb = os.path.join(out_dir, "landmarks_b.pinned")
        write_pinned_landmarks(pa, lists_a)
        write_pinned_landmarks(pb, lists_b)
    else:
        pa = os.path.join(out_dir, "landmarks_a.mrk.json")
        pb = os.path.join(out_dir, "landmarks_b.mrk.json")
        pts_a = [geo_a.point(idxs[0]).position() for idxs in lists_a]
        pts_b = [geo_b.point(idxs[0]).position() for idxs in lists_b]
        write_slicer_mrk_json(pa, labels, pts_a, "Fiducial")
        write_slicer_mrk_json(pb, labels, pts_b, "Fiducial")
    _set_parm_safe(node, "lm_file_a", pa)
    _set_parm_safe(node, "lm_file_b", pb)
    _set_parm_safe(node, "status", f"Exported {len(lists_a)} landmark(s) to {out_dir}")


def clear_landmarks(kwargs):
    node = kwargs["node"]
    node.parm("num_landmarks").set(0)
    _set_parm_safe(node, "status", "Cleared multiparm landmarks.")


def reset_pca_modes(kwargs):
    node = kwargs["node"]
    for k in range(1, 7):
        _set_parm_safe(node, f"pca_mode_{k}", 0.0)


def _atlas_dir_for_node(node):
    """Resolve the atlas folder containing ssm_modes.bin.

    Accepts: <atlas_out>, parent <work_dir> (auto-descends into atlas_out/), or a path
    to ssm_session.json / ssm_modes.bin directly.
    """
    raw = node.evalParm("atlas_model_dir").strip()
    if not raw:
        return _mode_output_dir(node, "atlas")
    p = os.path.abspath(os.path.expanduser(raw))
    if os.path.isfile(p):
        if os.path.basename(p) == "ssm_session.json":
            try:
                with open(p, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                ad = rec.get("atlas_dir", "")
                if ad and os.path.isfile(os.path.join(ad, "ssm_modes.bin")):
                    return os.path.abspath(ad)
            except Exception:
                pass
        p = os.path.dirname(p)
    if os.path.isfile(os.path.join(p, "ssm_modes.bin")):
        return p
    sub = os.path.join(p, "atlas_out")
    if os.path.isfile(os.path.join(sub, "ssm_modes.bin")):
        return sub
    return p


def export_pca_mode_vtks(node, atlas_dir=None):
    """Export +/- {1, 2, or 3} SD .vtk mode meshes into <atlas_dir>/pca_modes/."""
    if atlas_dir is None:
        atlas_dir = _atlas_dir_for_node(node)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    if not os.path.isfile(tmpl_path) or not os.path.isfile(os.path.join(atlas_dir, "ssm_modes.bin")):
        return 0
    tmpl = read_surface_mesh(tmpl_path)
    ssm = load_ssm_model(atlas_dir)
    n_avail = int(ssm["nModes"])
    if n_avail <= 0:
        return 0

    req = int(node.evalParm("pca_modes"))
    k_count = n_avail if req <= 0 else min(req, n_avail)
    sd_parm = node.parm("pca_export_sd")
    sd_mult = int(sd_parm.evalAsString()) if sd_parm is not None else 2

    out_sub = os.path.join(atlas_dir, "pca_modes")
    os.makedirs(out_sub, exist_ok=True)
    mean_pts = ssm["meanShape"]
    faces = tmpl["faces"]

    written = 0
    for m in range(k_count):
        delta = (float(sd_mult) * float(ssm["stdDevs"][m])) * ssm["modes"][m]
        for sign, tag in ((-1.0, f"minus{sd_mult}sd"), (1.0, f"plus{sd_mult}sd")):
            dvec = sign * delta
            pts = mean_pts + dvec
            dmag = np.linalg.norm(dvec, axis=1)
            fname = f"mode_{m + 1:02d}_{tag}.vtk"
            write_vtk_polydata(
                os.path.join(out_sub, fname),
                pts,
                faces,
                scalars={"mode_displacement_mm": dmag},
                vectors={"mode_displacement_vec": dvec},
                title=f"PCA Mode {m + 1} ({'+' if sign > 0 else '-'}{sd_mult} SD)",
            )
            written += 1
    return written


def export_pca_modes_button(kwargs):
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    sd_mult = int(node.parm("pca_export_sd").evalAsString())
    n_files = export_pca_mode_vtks(node, atlas_dir)
    if n_files == 0:
        _msg(f"No SSM model found in {atlas_dir}. Run Atlas & SSM first.", hou.severityType.Warning)
        return
    _set_parm_safe(node, "status", f"Exported {n_files} PCA mode VTKs (+/-{sd_mult} SD) to pca_modes/.")


def export_cohort_qa_button(kwargs):
    """Export full cohort QA summary CSV + per-subject QA-annotated VTK meshes to <atlas_dir>/qa_export/."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    if not os.path.isfile(tmpl_path):
        _msg(f"No Atlas template found in {atlas_dir}. Run Atlas & SSM first.", hou.severityType.Warning)
        return

    tmpl = _cached_mesh(node, "atlas_template", tmpl_path)
    ssm = _cached_ssm(node, atlas_dir)
    entries = _get_subject_entries(node, atlas_dir)
    if not entries:
        _msg(f"No resampled subjects found in {atlas_dir}/subjects/.", hou.severityType.Warning)
        return

    qa_dir = os.path.join(atlas_dir, "qa_export")
    os.makedirs(qa_dir, exist_ok=True)
    csv_path = os.path.join(qa_dir, "cohort_qa_summary.csv")

    pca_k_req = int(node.evalParm("atlas_pca_k")) if node.parm("atlas_pca_k") else 3
    fieldnames = [
        "subject_idx", "subject_name", "has_original_subject", "aligned_exact",
        "fwd_err_mean_mm", "fwd_err_median_mm", "fwd_err_p95_mm", "fwd_err_max_mm",
        "rev_err_mean_mm", "rev_err_median_mm", "rev_err_p95_mm", "rev_err_max_mm",
        "sym_chamfer_mean_mm", "sym_hausdorff_p95_mm", "sym_hausdorff_max_mm",
        "area_ratio_abs_p95", "local_sym_dir_median", "local_sym_dir_p95", "local_inverted_faces",
        "pca_k", "pca_var_explained_pct", "pca_err_mean_mm", "pca_err_p95_mm", "pca_err_max_mm",
        "solver_slices_unique", "solver_slices_total", "solver_missing",
        "solver_inverted_faces", "solver_total_faces", "solver_sym_dirichlet",
        "solver_phi_exact", "solver_verdict",
    ]

    rows = []
    vtk_written = 0
    for i, ent in enumerate(entries):
        b = _compute_subject_qa_bundle(node, atlas_dir, tmpl, ssm, ent, i, pca_k=pca_k_req)
        if b is None:
            continue
        fwd = b["fwd_err"]
        rev = b["rev_err"]
        dist = b["distortion"]
        pres = b["pca_residual_mm"]
        sq = b["report"] if isinstance(b["report"], dict) else {}
        qa_obj = sq.get("qa", {}) if isinstance(sq.get("qa"), dict) else {}

        has_o = bool(b["has_orig"])
        f_mean = float(np.mean(fwd)) if (has_o and len(fwd)) else 0.0
        f_med = float(np.median(fwd)) if (has_o and len(fwd)) else 0.0
        f_p95 = float(np.percentile(fwd, 95.0)) if (has_o and len(fwd)) else 0.0
        f_max = float(np.max(fwd)) if (has_o and len(fwd)) else 0.0
        r_mean = float(np.mean(rev)) if (has_o and len(rev)) else 0.0
        r_med = float(np.median(rev)) if (has_o and len(rev)) else 0.0
        r_p95 = float(np.percentile(rev, 95.0)) if (has_o and len(rev)) else 0.0
        r_max = float(np.max(rev)) if (has_o and len(rev)) else 0.0

        row = {
            "subject_idx": i,
            "subject_name": b["name"],
            "has_original_subject": int(has_o),
            "aligned_exact": int(bool(b["aligned_exact"])),
            "fwd_err_mean_mm": f"{f_mean:.6f}",
            "fwd_err_median_mm": f"{f_med:.6f}",
            "fwd_err_p95_mm": f"{f_p95:.6f}",
            "fwd_err_max_mm": f"{f_max:.6f}",
            "rev_err_mean_mm": f"{r_mean:.6f}",
            "rev_err_median_mm": f"{r_med:.6f}",
            "rev_err_p95_mm": f"{r_p95:.6f}",
            "rev_err_max_mm": f"{r_max:.6f}",
            "sym_chamfer_mean_mm": f"{0.5 * (f_mean + r_mean):.6f}",
            "sym_hausdorff_p95_mm": f"{max(f_p95, r_p95):.6f}",
            "sym_hausdorff_max_mm": f"{max(f_max, r_max):.6f}",
            "area_ratio_abs_p95": f"{float(np.percentile(np.abs(dist['log_area_ratio_f']), 95.0)) if len(dist['log_area_ratio_f']) else 0.0:.6f}",
            "local_sym_dir_median": f"{float(np.median(dist['sym_dir_f'])) if len(dist['sym_dir_f']) else 2.0:.6f}",
            "local_sym_dir_p95": f"{float(np.percentile(dist['sym_dir_f'], 95.0)) if len(dist['sym_dir_f']) else 2.0:.6f}",
            "local_inverted_faces": int(np.sum(dist["inv_face_mask"])),
            "pca_k": int(b["pca_k_used"]),
            "pca_var_explained_pct": f"{float(b['pca_var_pct']):.3f}",
            "pca_err_mean_mm": f"{float(np.mean(pres)) if len(pres) else 0.0:.6f}",
            "pca_err_p95_mm": f"{float(np.percentile(pres, 95.0)) if len(pres) else 0.0:.6f}",
            "pca_err_max_mm": f"{float(np.max(pres)) if len(pres) else 0.0:.6f}",
            "solver_slices_unique": int(sq.get("slicesUnique", 0)),
            "solver_slices_total": int(sq.get("slicesTotal", 0)),
            "solver_missing": int(sq.get("missing", 0)),
            "solver_inverted_faces": int(sq.get("invertedFaces", 0)),
            "solver_total_faces": int(sq.get("totalFaces", 0)),
            "solver_sym_dirichlet": f"{float(sq.get('symDirichlet', 0.0)):.6f}",
            "solver_phi_exact": int(bool(sq.get("phiExact", True))),
            "solver_verdict": str(qa_obj.get("verdict", "OK")),
        }
        rows.append(row)

        safe = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in b["name"]) or f"subject_{i:02d}"
        vtk_out = os.path.join(qa_dir, f"{safe}_qa.vtk")
        write_vtk_polydata(
            vtk_out,
            b["def_pts"],
            b["def_faces"],
            scalars={
                "surface_error_mm": fwd,
                "displacement_mm": b["disp_from_mean"],
                "log_area_ratio": dist["log_area_ratio_v"],
                "sym_dirichlet": dist["sym_dir_v"],
                "is_inverted": dist["is_inverted_v"],
                "pca_residual_mm": pres,
            },
            title=f"Correspondence QA: {b['name']}",
        )
        vtk_written += 1

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _set_parm_safe(
        node, "status",
        f"Exported QA CSV + {vtk_written} VTK(s) -> {qa_dir}",
    )


def run_parallel_analysis_mc(ssm, n_trials=1000, threshold="p95", seed=42, method="permutation"):
    """Parallel Analysis (Monte Carlo PCA noise floor) for 3D covariance-matrix SSMs.

    Methods:
      - 'permutation' (default, most rigorous — Buja & Eyuboglu 1992, SO(3)-invariant):
        Reconstructs the exact Procrustes-aligned centered vertex displacement tensor
        D (V, N, 3) from ssm_modes.bin and, in each Monte Carlo trial, independently
        permutes each vertex's 3D displacement vector across the N subjects. This is
        non-parametric, rotation-invariant in 3D, and preserves exact per-vertex
        heteroscedasticity and total variance while destroying cross-vertex covariance.
      - 'wishart' (Horn 1965 isotropic Gaussian null):
        Exact Bartlett decomposition of W_{N-1}(I, p_eff) with p_eff = 3V - 7 (Shape)
        or 3V - 6 (Form). Assumes equal isotropic noise variance across all vertices.

    Returns dict with:
      method, n_trials, p_eff, threshold, mean_pct (M,), p95_pct (M,), cutoff_pct (M,),
      keep_mask (M,), n_significant (int), note (str)
    """
    n_sub = int(ssm["nSubjects"])
    n_modes = int(ssm["nModes"])
    n_v = int(ssm["nVertices"])
    dof_removed = 7 if ssm["shapeSpace"] else 6
    p_eff = max(n_modes + 1, 3 * n_v - dof_removed)
    n_trials = max(10, int(n_trials))

    if n_sub < 3 or n_modes <= 1:
        ones = np.ones((n_modes,), dtype=np.float64) * 100.0
        return {
            "method": method,
            "n_trials": n_trials,
            "p_eff": p_eff,
            "threshold": threshold,
            "mean_pct": ones,
            "p95_pct": ones,
            "cutoff_pct": ones,
            "keep_mask": np.ones((n_modes,), dtype=bool),
            "n_significant": n_modes,
            "note": "Parallel Analysis requires N >= 3 subjects (N = 2 has only 1 mode = 100% var).",
        }

    rng = np.random.default_rng(None if int(seed) == 0 else int(seed))
    r = n_sub - 1

    # Use permutation if requested AND modes + pcScores are available in ssm
    can_permute = (
        method == "permutation"
        and "modes" in ssm and "pcScores" in ssm
        and ssm["modes"].shape[0] >= n_modes
        and ssm["pcScores"].shape == (n_sub, ssm["modes"].shape[0])
    )

    if can_permute:
        # Exact centered aligned displacement matrix D: (N, V, 3) -> transpose to (V, N, 3)
        modes_f32 = np.asarray(ssm["modes"], dtype=np.float32)       # (M, V, 3)
        scores_f32 = np.asarray(ssm["pcScores"], dtype=np.float32)   # (N, M)
        D_nv3 = np.tensordot(scores_f32, modes_f32, axes=([1], [0])) # (N, V, 3)
        D_nv3 -= D_nv3.mean(axis=0, keepdims=True)
        D_vn3 = np.ascontiguousarray(np.transpose(D_nv3, (1, 0, 2))) # (V, N, 3)

        pct_trials = np.empty((n_trials, n_modes), dtype=np.float64)
        for t in range(n_trials):
            # Permute each vertex's 3D vector independently across the N subjects (SO(3)-invariant)
            perm_vn3 = rng.permuted(D_vn3, axis=1)
            P = np.transpose(perm_vn3, (1, 0, 2)).reshape(n_sub, 3 * n_v)
            G = (P @ P.T).astype(np.float64)
            evals = np.linalg.eigvalsh(G)[::-1]
            evals = np.maximum(evals[:n_modes], 0.0)
            tot = max(float(evals.sum()), 1e-30)
            pct_trials[t] = 100.0 * (evals / tot)
        used_method = "permutation"
    else:
        A = np.zeros((n_trials, r, r), dtype=np.float64)
        for i in range(r):
            df = max(1, p_eff - i)
            A[:, i, i] = np.sqrt(rng.chisquare(df, size=n_trials))
        tril_i, tril_j = np.tril_indices(r, k=-1)
        if len(tril_i) > 0:
            A[:, tril_i, tril_j] = rng.standard_normal(size=(n_trials, len(tril_i)))

        G = np.matmul(A, np.swapaxes(A, -1, -2))
        evals = np.maximum(np.linalg.eigvalsh(G)[:, ::-1], 0.0)
        totals = np.maximum(evals.sum(axis=1, keepdims=True), 1e-30)
        pct_trials = 100.0 * (evals / totals)[:, :n_modes]
        used_method = "wishart"

    mean_pct = pct_trials.mean(axis=0)
    p95_pct = np.percentile(pct_trials, 95.0, axis=0)
    cutoff_pct = p95_pct if threshold == "p95" else mean_pct

    actual_pct = 100.0 * np.asarray(ssm["explained"][:n_modes], dtype=np.float64)
    keep_mask = np.zeros((n_modes,), dtype=bool)
    n_sig = 0
    for m in range(n_modes):
        if actual_pct[m] > cutoff_pct[m]:
            keep_mask[m] = True
            n_sig += 1
        else:
            break

    return {
        "method": used_method,
        "n_trials": n_trials,
        "p_eff": p_eff,
        "threshold": threshold,
        "mean_pct": mean_pct,
        "p95_pct": p95_pct,
        "cutoff_pct": cutoff_pct,
        "keep_mask": keep_mask,
        "n_significant": n_sig,
        "note": "",
    }


def save_ssm_session(node, atlas_dir=None, ssm=None, mc_res=None):
    """Write ssm_session.json into atlas_dir (and work_dir) so the SSM can be re-imported cleanly."""
    if atlas_dir is None:
        atlas_dir = _atlas_dir_for_node(node)
    if not os.path.isfile(os.path.join(atlas_dir, "ssm_modes.bin")):
        return None
    if ssm is None:
        ssm = load_ssm_model(atlas_dir)

    session = {
        "schema": "ims-ssm-session-v1",
        "atlas_dir": os.path.abspath(atlas_dir),
        "template_vtk": "atlas_template.vtk",
        "modes_bin": "ssm_modes.bin",
        "model_json": "ssm_model.json",
        "n_subjects": int(ssm["nSubjects"]),
        "n_vertices": int(ssm["nVertices"]),
        "n_modes": int(ssm["nModes"]),
        "shape_space": bool(ssm["shapeSpace"]),
        "pca_export_sd": node.parm("pca_export_sd").evalAsString() if node.parm("pca_export_sd") else "2",
        "slider_values": [float(node.evalParm(f"pca_mode_{k}")) for k in range(1, 7)],
        "parallel_analysis": {
            "enabled": bool(node.evalParm("mc_enable")) if node.parm("mc_enable") else True,
            "method": node.parm("mc_method").evalAsString() if node.parm("mc_method") else "permutation",
            "trials": int(node.evalParm("mc_trials")) if node.parm("mc_trials") else 1000,
            "threshold": node.parm("mc_threshold").evalAsString() if node.parm("mc_threshold") else "p95",
            "seed": int(node.evalParm("mc_seed")) if node.parm("mc_seed") else 42,
        },
    }
    if mc_res is not None:
        session["parallel_analysis"]["n_significant"] = int(mc_res["n_significant"])
        session["parallel_analysis"]["cutoff_pct"] = [float(x) for x in mc_res["cutoff_pct"]]
        session["parallel_analysis"]["keep_mask"] = [bool(x) for x in mc_res["keep_mask"]]

    out_path = os.path.join(atlas_dir, "ssm_session.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2)

    # Also write a convenience copy at the top of work_dir if atlas_dir is work_dir/atlas_out
    wdir = _work_dir(node)
    if os.path.isdir(wdir) and os.path.abspath(os.path.dirname(atlas_dir)) == os.path.abspath(wdir):
        try:
            with open(os.path.join(wdir, "ssm_session.json"), "w", encoding="utf-8") as f:
                json.dump(session, f, indent=2)
        except OSError:
            pass
    return out_path


def save_ssm_button(kwargs):
    node = kwargs["node"]
    path = save_ssm_session(node)
    if path is None:
        _msg("No SSM model found to save. Run Atlas & SSM first.", hou.severityType.Warning)
        return
    _set_parm_safe(node, "status", f"Saved SSM session -> {path}")


def load_ssm_button(kwargs):
    """Load an exported SSM folder (or work_dir / ssm_session.json) into the live PCA Mode Explorer."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    bin_path = os.path.join(atlas_dir, "ssm_modes.bin")
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    if not os.path.isfile(bin_path) or not os.path.isfile(tmpl_path):
        _msg(
            f"Could not find ssm_modes.bin and atlas_template.vtk in:\n{atlas_dir}\n\n"
            "Set 'Atlas Model Dir' to a previously exported work folder or atlas_out/ folder.",
            hou.severityType.Warning,
        )
        return

    # Restore saved session settings (Parallel Analysis + slider pose) if ssm_session.json exists
    sess_path = os.path.join(atlas_dir, "ssm_session.json")
    if os.path.isfile(sess_path):
        try:
            with open(sess_path, "r", encoding="utf-8") as f:
                sess = json.load(f)
            pa = sess.get("parallel_analysis", {})
            if "enabled" in pa:
                _set_parm_safe(node, "mc_enable", 1 if pa["enabled"] else 0)
            if "method" in pa:
                _set_parm_safe(node, "mc_method", str(pa["method"]))
            if "trials" in pa:
                _set_parm_safe(node, "mc_trials", int(pa["trials"]))
            if "threshold" in pa:
                _set_parm_safe(node, "mc_threshold", str(pa["threshold"]))
            if "seed" in pa:
                _set_parm_safe(node, "mc_seed", int(pa["seed"]))
            if "pca_export_sd" in sess:
                _set_parm_safe(node, "pca_export_sd", str(sess["pca_export_sd"]))
            sliders = sess.get("slider_values", [])
            for k, val in enumerate(sliders[:6], start=1):
                _set_parm_safe(node, f"pca_mode_{k}", float(val))
        except Exception:
            pass

    # Switch straight into interactive PCA Explorer (works with zero wired inputs)
    _set_parm_safe(node, "atlas_model_dir", atlas_dir)
    _set_parm_safe(node, "mode", "atlas")
    _set_parm_safe(node, "atlas_view", "pca")
    _clear_node_cache(node)
    ssm = sync_atlas_ui(node, export_vtks=False)
    _bump_result_version(node)
    if ssm is not None:
        _set_parm_safe(
            node, "status",
            f"Loaded SSM ({ssm['nSubjects']} subjects, {ssm['nModes']} modes) from {atlas_dir}"
        )


def run_mc_noise_filter_button(kwargs):
    node = kwargs["node"]
    res = sync_atlas_ui(node, export_vtks=False)
    if res is None:
        _msg("No SSM model found. Run Atlas & SSM first.", hou.severityType.Warning)
        return
    _bump_result_version(node)


def run_ssm_validation_button(kwargs):
    """Compute 3-Metric SSM Validation Triad (Compactness, Generalization, Specificity) & export CSV."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    entries = _get_subject_entries(node, atlas_dir)
    if len(entries) < 3:
        _msg("SSM Validation Triad requires at least 3 Atlas subjects.", hou.severityType.Warning)
        return
    X_list = []
    for idx, ent in enumerate(entries):
        m = _cached_mesh(node, f"qa_def_{idx}", ent["path"])
        if m is None:
            _msg(f"Missing resampled subject mesh: {ent['path']}", hou.severityType.Warning)
            return
        X_list.append(m["points"])
    X_all = np.asarray(X_list, dtype=np.float64)
    n_syn = int(node.evalParm("ssm_val_samples")) if node.parm("ssm_val_samples") else 200
    seed = int(node.evalParm("mc_seed")) if node.parm("mc_seed") else 42
    triad = compute_ssm_validation_triad(X_all, n_specificity_samples=n_syn, seed=seed)
    csv_out = export_ssm_validation_csv(triad, os.path.join(atlas_dir, "ssm_validation_triad.csv"))
    rep = format_ssm_validation_report(triad)
    prev = node.evalParm("ssm_summary").strip() if node.parm("ssm_summary") else ""
    if "SSM Validation Triad" in prev:
        prev = prev.split("\n\nSSM Validation Triad", 1)[0]
    _set_parm_safe(node, "ssm_summary", (prev + "\n\n" + rep).strip())
    _set_parm_safe(node, "status", f"Exported SSM Validation Triad -> {os.path.basename(csv_out)}")


def sync_atlas_ui(node, export_vtks=False):
    """Update ssm_active_modes (hiding unused/noise Mode sliders) and ssm_summary from ssm_modes.bin."""
    atlas_dir = _atlas_dir_for_node(node)
    bin_path = os.path.join(atlas_dir, "ssm_modes.bin")
    if not os.path.isfile(bin_path):
        return None
    try:
        ssm = load_ssm_model(atlas_dir)
    except Exception:
        return None

    n_sub = int(ssm["nSubjects"])
    n_modes = int(ssm["nModes"])
    max_rank = max(0, n_sub - 1)
    space = "Shape Space (Rigid+Scale)" if ssm["shapeSpace"] else "Form Space (Rigid Only)"

    mc_enabled = bool(node.evalParm("mc_enable")) if node.parm("mc_enable") else False
    mc_res = None
    active_modes = n_modes
    if mc_enabled and n_modes > 0:
        n_trials = int(node.evalParm("mc_trials")) if node.parm("mc_trials") else 1000
        thresh = node.parm("mc_threshold").evalAsString() if node.parm("mc_threshold") else "p95"
        method = node.parm("mc_method").evalAsString() if node.parm("mc_method") else "permutation"
        seed = int(node.evalParm("mc_seed")) if node.parm("mc_seed") else 42
        mc_res = run_parallel_analysis_mc(
            ssm, n_trials=n_trials, threshold=thresh, seed=seed, method=method
        )
        if n_sub >= 3:
            active_modes = max(1, int(mc_res["n_significant"])) if mc_res["n_significant"] > 0 else 0

    _set_parm_safe(node, "ssm_active_modes", active_modes)
    for k in range(active_modes + 1, 7):
        _set_parm_safe(node, f"pca_mode_{k}", 0.0)

    lines = [f"{n_sub} subjects -> {n_modes} PCA mode(s) (max N-1 = {max_rank}) | {space}"]
    if mc_res is not None:
        if mc_res["note"]:
            lines.append(f"Parallel Analysis ({mc_res['n_trials']} trials): {mc_res['note']}")
        else:
            lbl = "p95" if mc_res["threshold"] == "p95" else "mean"
            m_lbl = "3D-Vertex Permutation (Buja-Eyuboglu)" if mc_res["method"] == "permutation" else "Isotropic Wishart (Horn)"
            lines.append(
                f"Parallel Analysis [{m_lbl}, {mc_res['n_trials']} trials, {lbl}]: "
                f"{mc_res['n_significant']}/{n_modes} mode(s) above noise"
            )

    for m in range(min(n_modes, 6)):
        pct = 100.0 * float(ssm["explained"][m])
        cum = 100.0 * float(ssm["cumulative"][m])
        sd = float(ssm["stdDevs"][m])
        if mc_res is not None and not mc_res["note"]:
            cut = float(mc_res["cutoff_pct"][m])
            tag = "KEEP" if mc_res["keep_mask"][m] else "NOISE"
            lines.append(f"  Mode {m + 1}: {pct:5.1f}% var (cum {cum:5.1f}%, noise<{cut:4.1f}%) [{tag}]")
        else:
            lines.append(f"  Mode {m + 1}: {pct:5.1f}% var (cum {cum:5.1f}%, 1 SD = {sd:.3f})")

    _set_parm_safe(node, "ssm_summary", "\n".join(lines))

    if export_vtks:
        export_pca_mode_vtks(node, atlas_dir)
        save_ssm_session(node, atlas_dir=atlas_dir, ssm=ssm, mc_res=mc_res)
    return ssm


# ---------------------------------------------------------------------------
# Command construction for Pairwise, Atlas, and Projection
# ---------------------------------------------------------------------------

def _common_solver_flags(node, mode):
    args = []
    init_mode = node.parm("init_mode").evalAsString()
    if init_mode:
        args += ["--init-mode", init_mode]
    if node.evalParm("keep_largest_component"):
        args.append("--keep-largest-component")
    if node.evalParm("allow_incomplete"):
        args.append("--allow-incomplete")

    eps = float(node.evalParm("eps"))
    eps_sched = node.evalParm("eps_schedule").strip()
    if eps_sched:
        args += ["--eps-schedule", eps_sched]
    elif eps > 0.0:
        args += ["--eps", f"{eps:g}"]

    max_iters = int(node.evalParm("max_iters"))
    if max_iters > 0:
        args += ["--max-iters", str(max_iters)]

    threads = int(node.evalParm("threads"))
    if threads >= 0 and mode == "atlas":
        args += ["--threads", str(threads)]

    extra = node.evalParm("extra_cli_args").strip()
    if extra:
        args += shlex.split(extra)
    return args


def _build_pairwise_command(node, binary):
    wdir = _work_dir(node)
    out_dir = _mode_output_dir(node, "pairwise")
    os.makedirs(out_dir, exist_ok=True)
    in_dir = os.path.join(wdir, "inputs")
    os.makedirs(in_dir, exist_ok=True)

    inputs = node.inputs()
    file_a = node.evalParm("mesh_a_file").strip()
    file_b = node.evalParm("mesh_b_file").strip()

    geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
    geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None

    if geo_a is not None and not file_a:
        path_a = os.path.join(in_dir, "mesh_a.obj")
        write_geo_to_obj(geo_a, path_a)
    elif file_a and os.path.isfile(file_a):
        path_a = os.path.abspath(file_a)
    else:
        raise hou.NodeError("Pairwise mode requires Input 0 (Mesh A) or Mesh A File.")

    if geo_b is not None and not file_b:
        path_b = os.path.join(in_dir, "mesh_b.obj")
        write_geo_to_obj(geo_b, path_b)
    elif file_b and os.path.isfile(file_b):
        path_b = os.path.abspath(file_b)
    else:
        raise hou.NodeError("Pairwise mode requires Input 1 (Mesh B) or Mesh B File.")

    # CLI takes: <dir> <meshA_filename> <meshB_filename> when in same dir, or copy into in_dir
    if os.path.dirname(path_a) != os.path.dirname(path_b):
        dst_a = os.path.join(in_dir, "mesh_a" + os.path.splitext(path_a)[1])
        dst_b = os.path.join(in_dir, "mesh_b" + os.path.splitext(path_b)[1])
        if os.path.abspath(path_a) != os.path.abspath(dst_a):
            shutil.copy2(path_a, dst_a)
        if os.path.abspath(path_b) != os.path.abspath(dst_b):
            shutil.copy2(path_b, dst_b)
        data_dir = in_dir
        name_a, name_b = os.path.basename(dst_a), os.path.basename(dst_b)
    else:
        data_dir = os.path.dirname(path_a)
        name_a, name_b = os.path.basename(path_a), os.path.basename(path_b)

    metrics_json = os.path.join(out_dir, "metrics.json")
    cmd = [binary, data_dir, name_a, name_b, "--output", out_dir, "--metrics-json", metrics_json]

    # Landmarks: multiparm takes priority if populated, else file paths
    lists_a, lists_b, _labels = _collect_multiparm_landmarks(node, geo_a, geo_b)
    if lists_a:
        lm_a = os.path.join(in_dir, "picked_a.pinned")
        lm_b = os.path.join(in_dir, "picked_b.pinned")
        write_pinned_landmarks(lm_a, lists_a)
        write_pinned_landmarks(lm_b, lists_b)
        cmd += ["--landmarks-a", lm_a, "--landmarks-b", lm_b]
    else:
        lm_a = node.evalParm("lm_file_a").strip()
        lm_b = node.evalParm("lm_file_b").strip()
        if lm_a and lm_b:
            cmd += ["--landmarks-a", os.path.abspath(lm_a), "--landmarks-b", os.path.abspath(lm_b)]

    # Solver resolution mode
    res_mode = node.parm("solver_res_mode").evalAsString()
    if res_mode == "coarse_to_fine":
        cmd.append("--coarse-to-fine")
        ct = int(node.evalParm("coarse_target"))
        if ct > 0:
            cmd += ["--coarse-target", str(ct)]
        br = int(node.evalParm("band_rings"))
        if br > 0:
            cmd += ["--band-rings", str(br)]
    elif res_mode == "dense":
        cmd.append("--dense")

    phi_file = node.evalParm("phi_file").strip()
    if phi_file and os.path.isfile(phi_file):
        cmd += ["--phi", os.path.abspath(phi_file)]

    # Morph export
    if node.evalParm("export_morph"):
        n_frames = max(2, int(node.evalParm("morph_frames")))
        morph_mode = node.parm("morph_mode").evalAsString()
        cmd += ["--export-morph", str(n_frames), "--morph-mode", morph_mode]

    cmd += _common_solver_flags(node, "pairwise")
    cmd.append("--headless")

    # Record input stems so cook knows which *_mapped.* files to load
    meta = {
        "mode": "pairwise",
        "stem_a": os.path.splitext(name_a)[0],
        "stem_b": os.path.splitext(name_b)[0],
        "path_a": os.path.join(data_dir, name_a),
        "path_b": os.path.join(data_dir, name_b),
        "out_dir": out_dir,
        "metrics_json": metrics_json,
    }
    with open(os.path.join(out_dir, ".ims_run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return cmd, out_dir, metrics_json


def _build_atlas_command(node, binary):
    wdir = _work_dir(node)
    out_dir = _mode_output_dir(node, "atlas")
    os.makedirs(out_dir, exist_ok=True)

    cohort_src = node.parm("cohort_source").evalAsString()
    n_subjects_hint = None
    subject_sources = {}
    subject_source_list = []
    if cohort_src == "inputs":
        inputs = [inp for inp in node.inputs() if inp is not None]
        if len(inputs) < 2:
            raise hou.NodeError(
                "Atlas mode with 'Wired Inputs' requires at least 2 SOP inputs."
            )
        n_subjects_hint = len(inputs)
        cohort_dir = os.path.join(wdir, "cohort_inputs")
        if os.path.isdir(cohort_dir):
            shutil.rmtree(cohort_dir)
        os.makedirs(cohort_dir, exist_ok=True)
        for i, inp in enumerate(inputs):
            safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in inp.name())
            stem = f"{i:02d}_{safe_name}"
            obj_path = os.path.join(cohort_dir, f"{stem}.obj")
            write_geo_to_obj(inp.geometry(), obj_path)
            abs_p = os.path.abspath(obj_path)
            subject_sources[stem] = abs_p
            subject_source_list.append({"name": stem, "path": abs_p})
        atlas_arg = cohort_dir
    else:
        atlas_arg = node.evalParm("cohort_path").strip()
        if not atlas_arg or not os.path.exists(atlas_arg):
            raise hou.NodeError("Specify an existing Cohort Directory or Manifest file.")
        atlas_arg = os.path.abspath(atlas_arg)
        _exts = (".vtk", ".obj", ".ply", ".off")
        if os.path.isdir(atlas_arg):
            for fn in sorted(os.listdir(atlas_arg)):
                if fn.startswith("."):
                    continue
                fp = os.path.join(atlas_arg, fn)
                if os.path.isfile(fp) and os.path.splitext(fn)[1].lower() in _exts:
                    stem = os.path.splitext(fn)[0]
                    subject_sources[stem] = fp
                    subject_source_list.append({"name": stem, "path": fp})
        elif os.path.isfile(atlas_arg):
            base_dir = os.path.dirname(atlas_arg)
            try:
                with open(atlas_arg, "r", encoding="utf-8") as mf:
                    for raw_ln in mf:
                        ln = raw_ln.strip()
                        if not ln or ln.startswith("#"):
                            continue
                        cleaned = "".join(ch for ch in ln if ch not in '"[]').rstrip(", ")
                        mpath = cleaned.split(",", 1)[0].strip()
                        if not os.path.splitext(mpath)[1].lower() in _exts:
                            continue
                        if not os.path.isabs(mpath) and base_dir:
                            mpath = os.path.join(base_dir, mpath)
                        mpath = os.path.abspath(mpath)
                        stem = os.path.splitext(os.path.basename(mpath))[0]
                        subject_sources[stem] = mpath
                        subject_source_list.append({"name": stem, "path": mpath})
            except OSError:
                pass

    try:
        with open(os.path.join(out_dir, "cohort_subject_sources.json"), "w", encoding="utf-8") as sf:
            json.dump({"by_name": subject_sources, "ordered": subject_source_list}, sf, indent=2)
    except OSError:
        pass

    req_modes = int(node.evalParm("pca_modes"))
    if req_modes <= 0:
        # Auto: export all available N - 1 modes
        cli_pca_modes = max(1, n_subjects_hint - 1) if n_subjects_hint else 999
    elif n_subjects_hint is not None:
        cli_pca_modes = min(req_modes, max(1, n_subjects_hint - 1))
    else:
        cli_pca_modes = req_modes

    cmd = [
        binary,
        "--atlas", atlas_arg,
        "--output", out_dir,
        "--atlas-iters", str(max(1, int(node.evalParm("atlas_iters")))),
        "--pca-modes", str(cli_pca_modes),
    ]
    if node.parm("atlas_space").evalAsString() == "form":
        cmd.append("--form-space")

    p_aw = node.parm("atlas_workers")
    if p_aw is not None:
        aw = max(0, int(p_aw.eval()))
        if aw > 0:
            cmd += ["--atlas-workers", str(aw)]

    p_es1 = node.parm("early_stop_iter1")
    if p_es1 is not None and bool(p_es1.eval()):
        cmd.append("--early-stop-iter1")

    p_loo = node.parm("compute_loo")
    if p_loo is not None and not bool(p_loo.eval()):
        cmd.append("--no-loo")

    tmpl = node.evalParm("atlas_template").strip()
    if tmpl:
        cmd += ["--template", tmpl]

    cmd += _common_solver_flags(node, "atlas")
    cmd.append("--headless")

    report_json = os.path.join(out_dir, "atlas_report.json")
    return cmd, out_dir, report_json


def _build_project_command(node, binary):
    wdir = _work_dir(node)
    out_dir = _mode_output_dir(node, "project")
    os.makedirs(out_dir, exist_ok=True)

    inputs = node.inputs()
    subj_file = node.evalParm("project_mesh_file").strip()
    if len(inputs) > 0 and inputs[0] is not None and not subj_file:
        in_dir = os.path.join(wdir, "inputs")
        os.makedirs(in_dir, exist_ok=True)
        subj_path = os.path.join(in_dir, "project_subject.obj")
        write_geo_to_obj(inputs[0].geometry(), subj_path)
    elif subj_file and os.path.isfile(subj_file):
        subj_path = os.path.abspath(subj_file)
    else:
        raise hou.NodeError("Projection mode requires Input 0 or a Subject Mesh file.")

    atlas_dir = node.evalParm("atlas_model_dir").strip()
    if not atlas_dir:
        atlas_dir = _mode_output_dir(node, "atlas")
    atlas_dir = os.path.abspath(atlas_dir)
    if not os.path.isfile(os.path.join(atlas_dir, "ssm_modes.bin")):
        raise hou.NodeError(f"No ssm_modes.bin found in Atlas Model Dir: {atlas_dir}")

    cmd = [
        binary,
        "--project-subject", subj_path,
        "--atlas-model", atlas_dir,
        "--output", out_dir,
    ]
    cmd += _common_solver_flags(node, "project")
    cmd.append("--headless")

    stem = os.path.splitext(os.path.basename(subj_path))[0]
    proj_json = os.path.join(out_dir, f"{stem}_projection.json")
    meta = {"mode": "project", "stem": stem, "atlas_dir": atlas_dir, "out_dir": out_dir}
    with open(os.path.join(out_dir, ".ims_run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return cmd, out_dir, proj_json


# ---------------------------------------------------------------------------
# QA Summary Formatting
# ---------------------------------------------------------------------------

def _preflight_wired_inputs(node, mode):
    """Check wired SOP inputs for genus/boundary/manifold mismatches before launching the solver.

    Returns None if OK, or a human-readable error message explaining the mismatch.
    """
    if mode == "pairwise":
        if node.evalParm("mesh_a_file").strip() or node.evalParm("mesh_b_file").strip():
            return None
        inputs = [inp for inp in node.inputs()[:2] if inp is not None]
        if len(inputs) < 2:
            return None
    elif mode == "atlas":
        if node.parm("cohort_source").evalAsString() != "inputs":
            return None
        inputs = [inp for inp in node.inputs() if inp is not None]
        if len(inputs) < 2:
            return None
    else:
        return None

    keep_largest = bool(node.evalParm("keep_largest_component"))
    lines = []
    stats_list = []
    for i, inp in enumerate(inputs):
        geo = inp.geometry()
        if geo is None or len(geo.points()) == 0:
            return f"Input {i} [{inp.name()}] is empty. Wire a valid surface mesh before solving."
        st = analyze_geometry_topology(geo)
        stats_list.append((i, inp.name(), st))
        lines.append(format_topology_line(f"In{i} [{inp.name()}]", st))

    # If keep_largest_component is ON and a mesh has multiple components, let the C++ solver
    # drop the detached islands first before judging genus/boundary counts.
    has_multi_comp = any(st["components"] > 1 for _, _, st in stats_list)
    if has_multi_comp and keep_largest:
        _set_parm_safe(node, "topology_report", "\n".join(lines))
        return None

    problems = []
    non_man = [
        f"In{i} [{nm}] ({st['non_manifold_edges']} non-manifold edges)"
        for i, nm, st in stats_list if st["non_manifold_edges"] > 0
    ]
    if non_man:
        problems.append("Non-manifold geometry detected: " + ", ".join(non_man) + ".")

    ref_i, ref_nm, ref_st = stats_list[0]
    genus_diffs = []
    bnd_diffs = []
    for i, nm, st in stats_list[1:]:
        if st["genus"] != ref_st["genus"]:
            genus_diffs.append(f"In{i} [{nm}] has genus g={st['genus']}")
        if st["boundary_loops"] != ref_st["boundary_loops"]:
            bnd_diffs.append(f"In{i} [{nm}] has b={st['boundary_loops']} boundary loop(s)")

    if genus_diffs:
        problems.append(
            f"Genus mismatch: In{ref_i} [{ref_nm}] has genus g={ref_st['genus']}, but "
            + ", ".join(genus_diffs)
            + ". All input shapes must have the same genus (number of handles/tunnels)."
        )
    if bnd_diffs:
        problems.append(
            f"Open-boundary mismatch: In{ref_i} [{ref_nm}] has b={ref_st['boundary_loops']} boundary loop(s), but "
            + ", ".join(bnd_diffs)
            + ". All input shapes must have the same number of open holes."
        )

    if not problems:
        lines.append(f"\nOK: All wired inputs match (g={ref_st['genus']}, b={ref_st['boundary_loops']}).")
        _set_parm_safe(node, "topology_report", "\n".join(lines))
        return None

    if has_multi_comp and not keep_largest:
        problems.append(
            "Tip: One or more inputs have multiple disconnected components. "
            "If those are stray floating islands, enable 'Keep Largest Component' on the Topology & Solver tab."
        )
    else:
        problems.append(
            "Tip: Use the Topology & Solver tab ('Run Topology Pre-Flight' + 'Highlight Boundary Loops') "
            "to inspect each mesh's genus g and holes b."
        )

    full_msg = "\n".join(problems) + "\n\n--- Topology Pre-Flight ---\n" + "\n".join(lines)
    _set_parm_safe(node, "topology_report", "\n".join(lines) + "\n\n" + "\n".join(problems))
    return full_msg


def _extract_error_reason(log_path):
    """Extract the most informative error line(s) from the solver log when exit code != 0."""
    if not os.path.isfile(log_path):
        return "", []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip() and not ln.startswith("CMD:")]
    except OSError:
        return "", []

    keywords = (
        "error", "exception", "what():", "genus", "mismatch", "topology",
        "boundary", "non-manifold", "mirror", "abort", "failed", "cannot",
        "invalid", "terminate called",
    )
    hits = [ln for ln in lines if any(k in ln.lower() for k in keywords)]
    if hits:
        headline = hits[-1]
        if len(headline) > 140:
            headline = headline[:137] + "..."
        return headline, hits[-8:]
    if lines:
        headline = lines[-1]
        if len(headline) > 140:
            headline = headline[:137] + "..."
        return headline, lines[-6:]
    return "", []


def _summarize_run_output(mode, rc, log_path, report_json, elapsed):
    qa_lines = []
    if os.path.isfile(log_path):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = f.readlines()[-50:]
            for ln in tail:
                s = ln.strip()
                if s.startswith("[QA]") or "FAIL" in s or "WARN" in s:
                    qa_lines.append(s)
        except OSError:
            pass

    err_headline, err_lines = ("", [])
    if rc not in (0, 3):
        err_headline, err_lines = _extract_error_reason(log_path)

    if rc == 0:
        verdict = "PASS"
    elif rc == 3:
        verdict = "QA FAIL (exit 3)"
    elif err_headline:
        verdict = f"ERROR: {err_headline}"
    else:
        verdict = f"ERROR (exit {rc})"

    header = f"Mode: {mode} | Exit: {rc} ({verdict}) | Elapsed: {elapsed:.1f}s"
    body = [header]

    if err_lines:
        body.append("--- Error Details ---")
        body.extend(err_lines)

    if report_json and os.path.isfile(report_json):
        try:
            with open(report_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if "qa" in data and isinstance(data["qa"], dict):
                    qa = data["qa"]
                    body.append(f"QA Verdict: {qa.get('verdict', verdict)}")
                    for r in qa.get("reasons", []):
                        body.append(f"  - {r}")
                if mode == "project":
                    body.append(
                        f"Residuals (mm): mean={data.get('meanResidualMM', 0):.3f}, "
                        f"median={data.get('medianResidualMM', 0):.3f}, "
                        f"p95={data.get('p95ResidualMM', 0):.3f}, "
                        f"max={data.get('maxResidualMM', 0):.3f}"
                    )
                    if "mahalanobisDist" in data:
                        body.append(f"Mahalanobis Distance: {data['mahalanobisDist']:.3f}")
                    # Auto-score against saved group_classifier.json if present
                    scores = data.get("pcScores") or data.get("scores")
                    proj_dir = os.path.dirname(os.path.abspath(report_json))
                    meta_p = os.path.join(proj_dir, ".ims_run_meta.json")
                    if isinstance(scores, list) and scores and os.path.isfile(meta_p):
                        try:
                            with open(meta_p, "r", encoding="utf-8") as mf:
                                mdata = json.load(mf)
                            cls_p = os.path.join(mdata.get("atlas_dir", ""), "group_stats_export", "group_classifier.json")
                            if os.path.isfile(cls_p):
                                cls_res = score_projected_subject(scores, load_group_classifier(cls_p))
                                if cls_res is not None:
                                    body.append(format_classification_report(cls_res))
                                    cls_out = os.path.join(proj_dir, f"{mdata.get('stem', 'subject')}_classification.json")
                                    with open(cls_out, "w", encoding="utf-8") as cf:
                                        json.dump(cls_res, cf, indent=2)
                        except Exception:
                            pass
                if mode == "atlas" and isinstance(data.get("subjects"), list):
                    body.append("--- Per-Subject Correspondence QA ---")
                    for si, sq in enumerate(data["subjects"]):
                        qa_sub = sq.get("qa", {}) if isinstance(sq.get("qa"), dict) else {}
                        v_str = qa_sub.get("verdict", "OK")
                        phi_s = "EXACT" if sq.get("phiExact", True) else "DIFF"
                        body.append(
                            f"  [{si}] {sq.get('name', '?')}: "
                            f"slices={sq.get('slicesUnique', 0)}/{sq.get('slicesTotal', 0)}, "
                            f"invF={sq.get('invertedFaces', 0)}/{sq.get('totalFaces', 0)}, "
                            f"symDir={float(sq.get('symDirichlet', 0.0)):.3f}, "
                            f"Phi={phi_s} [{v_str}]"
                        )
        except Exception:
            pass

    if qa_lines:
        body.append("--- Log QA Lines ---")
        body.extend(qa_lines[-10:])
    return "\n".join(body), verdict


# ---------------------------------------------------------------------------
# Execution & Background Poller
# ---------------------------------------------------------------------------

def _poll_procs():
    if not _PROCS:
        if _CALLBACK_ON[0]:
            try:
                hou.ui.removeEventLoopCallback(_poll_procs)
            except Exception:
                pass
            _CALLBACK_ON[0] = False
        return

    done_keys = []
    for npath, rec in list(_PROCS.items()):
        proc = rec["proc"]
        rc = proc.poll()
        node = hou.node(npath)
        elapsed = time.time() - rec["start"]
        if rc is None:
            if node is not None:
                _set_parm_safe(node, "status", f"Running ({rec['mode']})... {elapsed:.1f}s")
            continue

        done_keys.append(npath)
        try:
            rec["log_handle"].close()
        except Exception:
            pass

        if node is not None:
            summary, verdict = _summarize_run_output(
                rec["mode"], rc, rec["log"], rec["report_json"], elapsed
            )
            _set_parm_safe(node, "status", f"{verdict} ({elapsed:.1f}s)")
            _set_parm_safe(node, "qa_report", summary)
            if rc not in (0, 3):
                _msg(summary, hou.severityType.Error)
            # Clear cached arrays for this node so reload reads fresh files
            _clear_node_cache(node)
            if node.evalParm("autoload") and rc in (0, 3):
                if rec["mode"] == "pairwise":
                    sync_playbar_to_morph(node)
                elif rec["mode"] == "atlas":
                    sync_atlas_ui(node, export_vtks=True)
                _bump_result_version(node)

    for k in done_keys:
        _PROCS.pop(k, None)


def run_solver(kwargs):
    node = kwargs["node"]
    npath = node.path()
    if npath in _PROCS and _PROCS[npath]["proc"].poll() is None:
        _msg("A solve is already running for this node. Click Cancel first.",
             hou.severityType.Warning)
        return

    binary = _binary_path(node)
    if not os.path.isfile(binary):
        raise hou.NodeError(f"implicit-minimal-matcher binary not found: {binary}")

    mode = node.parm("mode").evalAsString()
    preflight_err = _preflight_wired_inputs(node, mode)
    if preflight_err is not None:
        first_line = preflight_err.splitlines()[0]
        _set_parm_safe(node, "status", f"PRE-FLIGHT ERROR: {first_line}")
        _set_parm_safe(node, "qa_report", preflight_err)
        _msg(preflight_err, hou.severityType.Error)
        return

    if mode == "pairwise":
        cmd, out_dir, report_json = _build_pairwise_command(node, binary)
    elif mode == "atlas":
        cmd, out_dir, report_json = _build_atlas_command(node, binary)
    else:
        cmd, out_dir, report_json = _build_project_command(node, binary)

    log_file = _log_path(node, mode)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    log_handle = open(log_file, "w", encoding="utf-8")
    log_handle.write("CMD: " + " ".join(shlex.quote(c) for c in cmd) + "\n\n")
    log_handle.flush()

    t0 = time.time()
    use_bg = bool(node.evalParm("background")) and hou.isUIAvailable()

    if use_bg:
        proc = subprocess.Popen(
            cmd, stdout=log_handle, stderr=subprocess.STDOUT, cwd=_work_dir(node)
        )
        _PROCS[npath] = {
            "proc": proc,
            "start": t0,
            "log": log_file,
            "log_handle": log_handle,
            "mode": mode,
            "out_dir": out_dir,
            "report_json": report_json,
        }
        _set_parm_safe(node, "status", f"Started ({mode}) PID {proc.pid}...")
        if not _CALLBACK_ON[0]:
            hou.ui.addEventLoopCallback(_poll_procs)
            _CALLBACK_ON[0] = True
    else:
        _set_parm_safe(node, "status", f"Running ({mode}) blocking...")
        try:
            proc = subprocess.run(
                cmd, stdout=log_handle, stderr=subprocess.STDOUT, cwd=_work_dir(node)
            )
            rc = proc.returncode
        finally:
            log_handle.close()
        elapsed = time.time() - t0
        summary, verdict = _summarize_run_output(mode, rc, log_file, report_json, elapsed)
        _set_parm_safe(node, "status", f"{verdict} ({elapsed:.1f}s)")
        _set_parm_safe(node, "qa_report", summary)
        if rc not in (0, 3):
            _msg(summary, hou.severityType.Error)
        _clear_node_cache(node)
        if node.evalParm("autoload") and rc in (0, 3):
            if mode == "pairwise":
                sync_playbar_to_morph(node)
            elif mode == "atlas":
                sync_atlas_ui(node, export_vtks=True)
            _bump_result_version(node)


def cancel_solver(kwargs):
    node = kwargs["node"]
    rec = _PROCS.pop(node.path(), None)
    if rec is None:
        _set_parm_safe(node, "status", "No active run to cancel.")
        return
    try:
        rec["proc"].terminate()
    except Exception:
        pass
    try:
        rec["log_handle"].close()
    except Exception:
        pass
    _set_parm_safe(node, "status", "Cancelled.")


def reload_result(kwargs):
    node = kwargs["node"]
    _clear_node_cache(node)
    sync_playbar_to_morph(node)
    if node.parm("mode").evalAsString() == "atlas":
        sync_atlas_ui(node, export_vtks=False)
    _bump_result_version(node)


def show_log(kwargs):
    node = kwargs["node"]
    log_file = _log_path(node)
    if not os.path.isfile(log_file):
        _msg(f"No log file yet at:\n{log_file}", hou.severityType.Warning)
        return
    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if len(text) > 16000:
        text = "...(truncated)...\n" + text[-16000:]
    _msg(text, hou.severityType.Message)


def open_work_dir(kwargs):
    node = kwargs["node"]
    wdir = _work_dir(node)
    os.makedirs(wdir, exist_ok=True)
    if platform.system() == "Darwin":
        subprocess.Popen(["open", wdir])
    elif platform.system() == "Windows":
        os.startfile(wdir)
    else:
        subprocess.Popen(["xdg-open", wdir])


def clear_files(kwargs):
    node = kwargs["node"]
    wdir = _work_dir(node)
    if os.path.isdir(wdir):
        shutil.rmtree(wdir, ignore_errors=True)
    _clear_node_cache(node)
    _set_parm_safe(node, "status", "Cleared work folder.")
    _set_parm_safe(node, "qa_report", "")
    _bump_result_version(node)
