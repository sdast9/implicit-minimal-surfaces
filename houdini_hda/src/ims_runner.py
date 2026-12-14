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


import tempfile

_MATCHER_PROTOCOL = {"hdaProtocol": 2, "registrationGate": 2, "modelIdentity": "ims-ssm1-sha256-v1", "atlasManifest": 1}

_PROCS = {}          # node.sessionId() -> running surface solve
_CALLBACK_ON = [False]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _default_binary(node):
    configured = os.environ.get("IMS_MATCHER_BIN", "").strip()
    if configured:
        return os.path.abspath(os.path.expanduser(configured))
    folder = os.path.dirname(node.type().definition().libraryFilePath())
    name = "implicit-minimal-matcher" + (".exe" if os.name == "nt" else "")
    return os.path.abspath(os.path.join(folder, "..", "build", "bin", name))


def _binary_path(node):
    configured = node.evalParm("matcher_bin").strip()
    return os.path.abspath(os.path.expanduser(configured)) if configured else _default_binary(node)


def _check_matcher(binary, node=None):
    try:
        result = subprocess.run([binary, "--ims-capabilities"], timeout=10,
                                capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"--ims-capabilities failed (exit {result.returncode}). "
                             "This may be an older build.")
        caps = json.loads(result.stdout)
        if not isinstance(caps, dict) or any(caps.get(k) != v for k, v in _MATCHER_PROTOCOL.items()):
            version = caps.get("hdaProtocol", "unknown") if isinstance(caps, dict) else "unknown"
            raise ValueError(f"Reported HDA protocol {version}. This asset requires protocol "
                             f"{_MATCHER_PROTOCOL['hdaProtocol']} and atlas manifest support.")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        hint = ""
        if node is not None:
            if node.evalParm("matcher_bin").strip():
                hint = "\nThis node has a saved path. Choose Use Default Matcher to check the default build."
            elif os.environ.get("IMS_MATCHER_BIN", "").strip():
                hint = "\nCheck the IMS_MATCHER_BIN environment variable."
            else:
                hint = "\nBuild implicit-minimal-matcher from the same revision as this asset."
            hint += " You can also select a compatible Matcher Binary by absolute path."
        raise hou.NodeError(f"Incompatible Matcher Binary. {exc}\n{binary}{hint}") from None


def use_default_matcher_button(kwargs):
    """Only replace a saved override at the user's request, after the default passes."""
    node = kwargs["node"]
    if node.sessionId() in _PROCS:
        _msg("Wait for the running solve to finish.", hou.severityType.Warning)
        return
    binary = _default_binary(node)
    try:
        _check_matcher(binary)
        node.parm("matcher_bin").set("", follow_parm_reference=False)
    except hou.Error as exc:
        _msg(f"{exc.instanceMessage()}\nThe saved path was kept. Select an executable built from this revision "
             "or update IMS_MATCHER_BIN.", hou.severityType.Warning)
        return
    _set_parm_safe(node, "status", f"Verified default matcher: {binary}")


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
    key = "projection" if mode == "project" else mode
    root = os.path.join(base, key + "_out")
    if _is_curve_mode(node):
        return root
    run = node.userData("ims_run_" + mode)
    if run and run.startswith("run-") and os.path.basename(run) == run:
        return os.path.join(root, run)
    return root


def _begin_surface_run(node, mode):
    # Keep earlier results intact. Persist the attempt on the node, including failures.
    key = "projection" if mode == "project" else mode
    root = os.path.join(_work_dir(node), key + "_out")
    os.makedirs(root, exist_ok=True)
    folder = tempfile.mkdtemp(dir=root, prefix="run-")
    node.setUserData("ims_run_" + mode, os.path.basename(folder))
    _clear_node_cache(node)
    _bump_result_version(node)
    return folder


def _log_path(node, mode=None):
    if mode is None:
        mode = node.parm("mode").evalAsString()
    return os.path.join(_mode_output_dir(node, mode), f"ims_{mode}.log")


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
    """Return the number of exported morph_*.vtk or morph_*.json frames, or the morph_frames parm fallback."""
    out_dir = _mode_output_dir(node, "pairwise")
    frames = sorted(glob.glob(os.path.join(out_dir, "morph", "morph_*.vtk")))
    if len(frames) < 2:
        frames = sorted(glob.glob(os.path.join(out_dir, "morph", "morph_*.json")))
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

def _is_multi_part(node):
    p = node.parm("multi_part_mode")
    return bool(p.eval()) if p is not None else False


def _part_attrib_name(node):
    p = node.parm("part_attrib")
    return p.evalAsString().strip() if p is not None else "name"


def _is_curve_mode(node):
    p = node.parm("geom_type")
    return p is not None and p.evalAsString() == "curve"


def _curve_closure_mode(node):
    p = node.parm("curve_closed")
    return p.evalAsString() if p is not None else "auto"


def _curve_n_samples(node):
    p = node.parm("curve_n_samples")
    return max(16, int(p.eval())) if p is not None else 128


def check_topology(kwargs):
    node = kwargs["node"]
    inputs = node.inputs()
    lines = []
    if not inputs:
        lines.append("No SOP inputs wired.")
        _set_parm_safe(node, "topology_report", "\n".join(lines))
        return

    if _is_curve_mode(node):
        part_attr = _part_attrib_name(node)
        closure = _curve_closure_mode(node)
        ref_count = None
        mismatches = []
        for i, inp in enumerate(inputs):
            if inp is None:
                continue
            geo = inp.geometry()
            if geo is None:
                lines.append(f"Input {i} ({inp.name()}): <empty>")
                continue
            curves = extract_hou_curves(geo, part_attrib=part_attr, closure_mode=closure)
            lines.append(f"In{i} [{inp.name()}]: {len(curves)} curve(s)")
            for c in curves:
                kind = "closed" if c["closed"] else "open"
                lines.append(f"  curve '{c['name']}': {len(c['points'])} pts ({kind})")
            if ref_count is None:
                ref_count = len(curves)
            elif len(curves) != ref_count:
                mismatches.append(f"In{i} has {len(curves)} curves vs In0={ref_count}")
        if mismatches:
            lines.append("\nCURVE MISMATCH: " + "; ".join(mismatches))
        elif ref_count is not None:
            lines.append(f"\nOK: All wired inputs have {ref_count} curve(s).")
        _set_parm_safe(node, "topology_report", "\n".join(lines))
        return

    if _is_multi_part(node):
        part_attr = _part_attrib_name(node)
        ref_parts = None
        mismatches = []
        for i, inp in enumerate(inputs):
            if inp is None:
                continue
            geo = inp.geometry()
            if geo is None:
                lines.append(f"Input {i} ({inp.name()}): <empty>")
                continue
            parts = extract_hou_geo_parts(geo, part_attrib=part_attr)
            lines.append(f"In{i} [{inp.name()}]: {len(parts)} part(s) (attr='{part_attr or 'components'}')")
            part_map = {}
            for pt in parts:
                st = analyze_mesh_topology_np(pt["points"], pt["faces"])
                part_map[pt["name"]] = st
                lines.append("  " + format_topology_line(f"part '{pt['name']}'", st))
            if ref_parts is None:
                ref_parts = part_map
            else:
                if set(part_map.keys()) != set(ref_parts.keys()):
                    mismatches.append(f"In{i} parts={sorted(part_map.keys())}")
                else:
                    for pname, ref_st in ref_parts.items():
                        st = part_map[pname]
                        if st["genus"] != ref_st["genus"] or st["boundary_loops"] != ref_st["boundary_loops"]:
                            mismatches.append(
                                f"In{i}[{pname}] (g={st['genus']}, b={st['boundary_loops']} vs g={ref_st['genus']}, b={ref_st['boundary_loops']})"
                            )
        if mismatches:
            lines.append("\nMULTI-PART MISMATCH: " + "; ".join(mismatches))
        elif ref_parts is not None:
            lines.append(f"\nOK: All wired inputs match across {len(ref_parts)} part(s).")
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
                f"(enable Multi-Part Geometry Mode for assemblies, or Keep Largest Component if detached islands)."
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
    root = os.path.join(_work_dir(node), "cleaned_inputs")
    os.makedirs(root, exist_ok=True)
    out_dir = tempfile.mkdtemp(dir=root, prefix="clean-")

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

def _checked_pick(text, count, kind, where):
    try:
        ids = parse_point_selection_string(text, count, strict=True)
    except ValueError as exc:
        raise hou.NodeError(f"{where}: {exc}") from exc
    if kind == "point" and len(ids) != 1:
        raise hou.NodeError(f"{where}: select exactly one point.")
    if kind == "curve" and (len(ids) < 2 or any(a == b for a, b in zip(ids, ids[1:]))):
        raise hou.NodeError(f"{where}: select at least two ordered points without consecutive duplicates.")
    if kind not in ("point", "curve"):
        raise hou.NodeError(f"{where}: choose Point or Geodesic Curve.")
    return ids


def _collect_multiparm_landmarks(node, geo_a, geo_b):
    """Validate complete, ordered wired pairs before writing any pins."""
    n = int(node.evalParm("num_landmarks"))
    if not n:
        return [], [], []
    if any(node.evalParm(k).strip() for k in ("mesh_a_file", "mesh_b_file", "lm_file_a", "lm_file_b")):
        raise hou.NodeError("Picked landmarks require wired meshes. Clear both mesh and landmark file fields or remove the picks.")
    if geo_a is None or geo_b is None:
        raise hou.NodeError("Wire both inputs before using picked landmarks.")
    n_a, n_b = len(geo_a.points()), len(geo_b.points())
    lists_a, lists_b, labels = [], [], []
    for i in range(1, n + 1):
        kind = node.parm(f"lm_type{i}").evalAsString()
        lists_a.append(_checked_pick(node.evalParm(f"lm_a{i}"), n_a, kind, f"Landmark {i}, Mesh A"))
        lists_b.append(_checked_pick(node.evalParm(f"lm_b{i}"), n_b, kind, f"Landmark {i}, Mesh B"))
        label = node.evalParm(f"lm_label{i}").strip()
        labels.append(label if label and label != "L-#" else f"L-{i}")
    return lists_a, lists_b, labels


def _landmark_export_folder(node, fmt, labels, groups, subfolder):
    if fmt == "mrk_json":
        if any(len(ids) != 1 for ids in groups):
            raise hou.NodeError("Choose Vertex Indices (.pinned) to preserve all ordered curve points.")
        if len({label.casefold() for label in labels}) != len(labels):
            raise hou.NodeError("Slicer point labels must be unique. Check for duplicate names.")
    elif fmt != "pinned":
        raise hou.NodeError("Choose a supported landmark export format.")
    parent = os.path.join(_work_dir(node), subfolder)
    os.makedirs(parent, exist_ok=True)
    return tempfile.mkdtemp(dir=parent, prefix="export-")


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

    fmt = node.parm("lm_export_fmt").evalAsString()
    out_dir = _landmark_export_folder(node, fmt, labels, lists_a, "landmarks")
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
    _update_landmark_source_banner(node)
    _set_parm_safe(node, "status", f"Exported {len(lists_a)} landmark(s) to {out_dir}")


def _update_landmark_source_banner(node):
    """Update the read-only lm_active_source status string on the Landmarks tab."""
    if node is None or node.parm("lm_active_source") is None:
        return
    n_mp = int(node.evalParm("num_landmarks")) if node.parm("num_landmarks") else 0
    valid_mp = 0
    for i in range(1, n_mp + 1):
        pa = node.parm(f"lm_a{i}")
        pb = node.parm(f"lm_b{i}")
        if pa is not None and pb is not None and pa.evalAsString().strip() and pb.evalAsString().strip():
            valid_mp += 1
    fa = node.evalParm("lm_file_a").strip() if node.parm("lm_file_a") else ""
    fb = node.evalParm("lm_file_b").strip() if node.parm("lm_file_b") else ""
    has_file_mesh = any(node.evalParm(k).strip() for k in ("mesh_a_file", "mesh_b_file"))
    if n_mp and (fa or fb or has_file_mesh):
        msg = "Conflict. Clear the file fields or remove the wired picks."
    elif valid_mp != n_mp:
        msg = "Incomplete: enter both sides of every pair or remove unused rows"
    elif valid_mp:
        msg = f"Picked pairs ({valid_mp}). Point indices are checked at solve time."
    elif fa and fb:
        msg = f"Active: files ({os.path.basename(fa)} + {os.path.basename(fb)})"
    elif fa or fb:
        msg = "Incomplete: set BOTH Landmark File A and B before solving"
    elif has_file_mesh:
        msg = "No explicit landmarks. The solver checks for matching sidecars next to the mesh files."
    else:
        msg = "None — automatic 0-landmark solve"
    _set_parm_safe(node, "lm_active_source", msg)


def on_landmarks_changed(kwargs):
    node = kwargs["node"]
    _update_landmark_source_banner(node)
    _bump_result_version(node)


def clear_landmarks(kwargs):
    node = kwargs["node"]
    _set_parm_safe(node, "num_landmarks", 0)
    _set_parm_safe(node, "lm_file_a", "")
    _set_parm_safe(node, "lm_file_b", "")
    _update_landmark_source_banner(node)
    _bump_result_version(node)
    _set_parm_safe(node, "status", "Cleared all landmarks (picked pairs and landmark files).")


# ---------------------------------------------------------------------------
# Cohort Atlas Landmark helpers & callbacks
# ---------------------------------------------------------------------------

def _get_cohort_subject_specs(node):
    """Return ordered list of cohort subjects: [{'idx', 'name', 'path'}]."""
    cohort_src = node.parm("cohort_source").evalAsString() if node.parm("cohort_source") else "inputs"
    specs = []
    if cohort_src == "inputs":
        inputs = [inp for inp in node.inputs() if inp is not None]
        for i, inp in enumerate(inputs):
            safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in inp.name())
            specs.append({"idx": i, "name": f"{i:02d}_{safe_name}", "path": ""})
        return specs

    atlas_arg = node.evalParm("cohort_path").strip() if node.parm("cohort_path") else ""
    if not atlas_arg or not os.path.exists(atlas_arg):
        return specs
    atlas_arg = os.path.abspath(os.path.expanduser(atlas_arg))
    exts = (".vtk", ".obj", ".ply", ".off")
    if os.path.isdir(atlas_arg):
        idx = 0
        for fn in sorted(os.listdir(atlas_arg)):
            if fn.startswith("."):
                continue
            fp = os.path.join(atlas_arg, fn)
            if os.path.isfile(fp) and os.path.splitext(fn)[1].lower() in exts:
                specs.append({"idx": idx, "name": os.path.splitext(fn)[0], "path": fp})
                idx += 1
    elif os.path.isfile(atlas_arg):
        base_dir = os.path.dirname(atlas_arg)
        idx = 0
        try:
            with open(atlas_arg, "r", encoding="utf-8") as mf:
                for raw_ln in mf:
                    ln = raw_ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    cleaned = "".join(ch for ch in ln if ch not in '"[]').rstrip(", ")
                    mpath = cleaned.split(",", 1)[0].strip()
                    if os.path.splitext(mpath)[1].lower() not in exts:
                        continue
                    if not os.path.isabs(mpath) and base_dir:
                        mpath = os.path.join(base_dir, mpath)
                    mpath = os.path.abspath(mpath)
                    specs.append({"idx": idx, "name": os.path.splitext(os.path.basename(mpath))[0], "path": mpath})
                    idx += 1
        except OSError:
            pass
    return specs


def _detect_sidecar_landmark_file(mesh_path):
    if not mesh_path:
        return ""
    stem = os.path.splitext(mesh_path)[0]
    for ext in (".mrk.json", ".fcsv", ".pinned"):
        cand = stem + ext
        if os.path.isfile(cand):
            return cand
    return ""


def sync_atlas_landmark_subjects(kwargs):
    """Fill wired picks and file rows without reassigning an earlier subject's annotations."""
    node = kwargs["node"]
    specs = _get_cohort_subject_specs(node)
    if not specs:
        _msg("No cohort inputs or folder meshes found to sync.", hou.severityType.Warning)
        return
    names = [sp["name"] for sp in specs]
    if len(set(names)) != len(names) or any(
            not name or name != name.strip() or any(c in name for c in '$`,"[]\r\n') for name in names):
        raise hou.NodeError("Sync requires unique mesh stems that can be used as literal subject names.")
    files = _collect_atlas_landmark_files(node, strict=True)
    if set(files) - set(names):
        raise hou.NodeError("A landmark file belongs to a subject outside this cohort. Review its subject before syncing.")

    # Check all old values before resizing any multiparm. Changing wiring can
    # change the subject at an existing index without changing the row number.
    wired = node.parm("cohort_source").evalAsString() == "inputs"
    ng = int(node.evalParm("atlas_num_lm_groups"))
    if ng and not wired:
        raise hou.NodeError("Picked landmark groups require wired inputs. Review or clear them before syncing a folder.")
    saved = {}
    for g in range(1, ng + 1):
        old_n = int(node.evalParm(f"atlas_lm_pts_{g}"))
        for r in range(1, old_n + 1):
            text = node.evalParm(f"atlas_lm_pt_{g}_{r}").strip()
            if not text:
                continue
            idx = int(node.evalParm(f"atlas_lm_subj_idx_{g}_{r}"))
            name = node.evalParm(f"atlas_lm_subj_name_{g}_{r}").strip()
            if not 0 <= idx < len(names) or (name and name != names[idx]) or (g, idx) in saved:
                raise hou.NodeError(f"Check landmark group {g}, row {r}. Sync cannot reassign a pick to another subject.")
            saved[g, idx] = text

    for g in range(1, ng + 1):
        node.parm(f"atlas_lm_pts_{g}").set(len(specs))
        for r, sp in enumerate(specs, start=1):
            idx = sp["idx"]
            _set_parm_safe(node, f"atlas_lm_subj_idx_{g}_{r}", idx)
            _set_parm_safe(node, f"atlas_lm_subj_name_{g}_{r}", sp["name"])
            _set_parm_safe(node, f"atlas_lm_pt_{g}_{r}", saved.get((g, idx), ""))

    # Leave automatic sidecars and manifest paths to the solver.
    node.parm("atlas_num_lm_files").set(len(specs))
    for r, name in enumerate(names, start=1):
        _set_parm_safe(node, f"atlas_lm_file_subj{r}", name)
        _set_parm_safe(node, f"atlas_lm_file_path{r}", files.get(name, ""))
    _update_atlas_landmark_source_banner(node)
    _bump_result_version(node)
    _set_parm_safe(node, "status", f"Synced {len(specs)} cohort subject(s) into Landmarks tab.")


def _collect_atlas_multiparm_landmarks(node, strict=False):
    """Allow partial viewport previews. Solve and export require complete groups."""
    per_idx, per_name, groups = {}, {}, []
    ng = int(node.evalParm("atlas_num_lm_groups"))
    if not ng:
        return per_idx, per_name, groups
    if node.parm("cohort_source").evalAsString() != "inputs":
        if strict:
            raise hou.NodeError("Picked cohort landmarks require wired inputs. Remove the groups to use a folder or manifest.")
        return per_idx, per_name, groups
    inputs = node.inputs()
    specs = _get_cohort_subject_specs(node)
    if strict:
        if len(specs) < 2 or any(inp is None for inp in inputs[:len(specs)]):
            raise hou.NodeError("Wire at least two consecutive inputs starting with Input 0 for cohort picks.")
        if _collect_atlas_landmark_files(node, strict=True):
            raise hou.NodeError("Choose one cohort landmark source. Clear the landmark files or remove the picked groups.")
        template_lm = node.evalParm("atlas_template_lm_file").strip()
        if template_lm and not template_lm.lower().endswith(".pinned"):
            raise hou.NodeError("Use ordered .pinned template landmarks with wired picks, or supply named files for every subject.")

    sizes = []
    for inp in inputs:
        if inp is None:
            continue
        geo = inp.geometry()
        sizes.append(len(geo.points()) if geo is not None else 0)
    for g in range(1, ng + 1):
        label = node.evalParm(f"atlas_lm_label{g}").strip()
        kind = node.parm(f"atlas_lm_type{g}").evalAsString()
        nr = int(node.evalParm(f"atlas_lm_pts_{g}"))
        if strict and nr != len(specs):
            raise hou.NodeError(f"Landmark group {g} needs one pick per wired subject. Sync subjects and complete every row.")
        picks, seen = [], set()
        for r in range(1, nr + 1):
            idx = int(node.evalParm(f"atlas_lm_subj_idx_{g}_{r}"))
            name = node.evalParm(f"atlas_lm_subj_name_{g}_{r}").strip()
            text = node.evalParm(f"atlas_lm_pt_{g}_{r}")
            if not 0 <= idx < len(specs) or idx in seen or (name and name != specs[idx]["name"]):
                if strict:
                    raise hou.NodeError(f"Check landmark group {g}, row {r}. Each input must appear once with its matching subject name.")
                continue
            seen.add(idx)
            name = specs[idx]["name"]
            if strict:
                ids = _checked_pick(text, sizes[idx], kind, f"Landmark group {g}, Input {idx}")
            else:
                ids = parse_point_selection_string(text, sizes[idx])
            if ids:
                picks.append((idx, name, ids))
                per_idx.setdefault(idx, []).append(ids)
                per_name.setdefault(name, []).append(ids)
        if picks:
            groups.append({"label": label if label and label != "L-#" else f"L-{g}", "type": kind, "picks": picks})
    return per_idx, per_name, groups


def _collect_atlas_landmark_files(node, strict=False):
    """Return dict {subj_name: abs_path} from atlas_num_lm_files."""
    out = {}
    p_nf = node.parm("atlas_num_lm_files")
    if p_nf is None:
        return out
    nf = int(p_nf.eval())
    for r in range(1, nf + 1):
        p_sn = node.parm(f"atlas_lm_file_subj{r}")
        p_fp = node.parm(f"atlas_lm_file_path{r}")
        if p_sn is None or p_fp is None:
            if strict:
                raise hou.NodeError(f"Incomplete cohort landmark file row {r}.")
            continue
        sn = p_sn.evalAsString().strip()
        fp = p_fp.evalAsString().strip()
        if fp:
            ap = os.path.abspath(os.path.expanduser(fp))
            if strict and any(c in ap for c in ',"[]\r\n'):
                raise hou.NodeError(f"The landmark path in row {r} contains a character reserved by the cohort manifest.")
            if strict and (not sn or sn in out or not os.path.isfile(ap)):
                raise hou.NodeError(f"Check cohort landmark row {r}. Provide a unique subject and an existing file.")
            if sn and os.path.isfile(ap):
                out[sn] = ap
    return out


def export_atlas_landmarks(kwargs):
    """Export complete wired groups without changing the active landmark source."""
    node = kwargs["node"]
    per_idx, _per_name, groups = _collect_atlas_multiparm_landmarks(node, strict=True)
    if not groups:
        _msg("No picked cohort landmarks to export.", hou.severityType.Warning)
        return
    fmt = node.parm("lm_export_fmt").evalAsString()
    labels = [group["label"] for group in groups]
    out_dir = _landmark_export_folder(node, fmt, labels, per_idx[0], "atlas_landmarks")
    inputs = node.inputs()
    for sp in _get_cohort_subject_specs(node):
        idx, stem = sp["idx"], sp["name"]
        rows = per_idx[idx]
        if fmt == "mrk_json":
            geo = inputs[idx].geometry()
            positions = [geo.point(ids[0]).position() for ids in rows]
            write_slicer_mrk_json(os.path.join(out_dir, stem + ".mrk.json"), labels, positions)
        else:
            write_pinned_landmarks(os.path.join(out_dir, stem + ".pinned"), rows)
    _update_atlas_landmark_source_banner(node)
    _set_parm_safe(node, "status", f"Exported cohort landmarks for {len(per_idx)} subject(s) to {out_dir}")


def _update_atlas_landmark_source_banner(node):
    if node is None or node.parm("atlas_lm_active_source") is None:
        return
    ng = int(node.evalParm("atlas_num_lm_groups"))
    nf = int(node.evalParm("atlas_num_lm_files"))
    files = sum(bool(p and p.evalAsString().strip())
                for p in (node.parm(f"atlas_lm_file_path{r}") for r in range(1, nf + 1)))
    wired = node.parm("cohort_source").evalAsString() == "inputs"
    if ng and (files or not wired):
        msg = "Conflict. Choose wired picks, per-subject files or a folder without picked groups."
    elif ng:
        msg = f"Picked groups ({ng}). Every wired subject needs one pick per group."
    elif files:
        msg = f"Per-subject files ({files}). Subject names and paths are checked at solve time."
    elif not wired:
        msg = "The solver checks the cohort manifest and mesh sidecars for landmarks."
    else:
        msg = "No subject landmarks selected."
    if node.evalParm("atlas_template_lm_file").strip():
        msg += " A template landmark file is selected."
    _set_parm_safe(node, "atlas_lm_active_source", msg)


def on_atlas_landmarks_changed(kwargs):
    node = kwargs["node"]
    _update_atlas_landmark_source_banner(node)
    _bump_result_version(node)


def clear_atlas_landmarks(kwargs):
    node = kwargs["node"]
    _set_parm_safe(node, "atlas_num_lm_groups", 0)
    _set_parm_safe(node, "atlas_num_lm_files", 0)
    _set_parm_safe(node, "atlas_template_lm_file", "")
    _update_atlas_landmark_source_banner(node)
    _bump_result_version(node)
    _set_parm_safe(node, "status", "Cleared all cohort landmarks (groups, files, and template file).")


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
        # A copied run carries its own model. Its saved absolute path may
        # still point to a different run on the original machine.
        if (os.path.basename(p) == "ssm_session.json"
                and not os.path.isfile(os.path.join(os.path.dirname(p), "ssm_modes.bin"))):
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
            "solver_verdict": str(qa_obj.get("status", "UNKNOWN")),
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
      - 'permutation' (vertex-wise vector shuffle):
        Reconstructs the centered vertex displacement tensor from the retained modes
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

    if method == "permutation" and not can_permute:
        raise ValueError("Vertex permutation requires the fitted modes and matching subject scores.")
    if can_permute:
        # Centered aligned displacement matrix D: (N, V, 3) -> transpose to (V, N, 3)
        modes_f32 = np.asarray(ssm["modes"], dtype=np.float32)       # (M, V, 3)
        scores_f32 = np.asarray(ssm["pcScores"], dtype=np.float32)   # (N, M)
        D_nv3 = np.tensordot(scores_f32, modes_f32, axes=([1], [0])) # (N, V, 3)
        D_nv3 -= D_nv3.mean(axis=0, keepdims=True)
        D_vn3 = np.ascontiguousarray(np.transpose(D_nv3, (1, 0, 2))) # (V, N, 3)

        pct_trials = np.empty((n_trials, n_modes), dtype=np.float64)
        subject_ids = np.broadcast_to(np.arange(n_sub), (n_v, n_sub))
        for t in range(n_trials):
            # One permutation per vertex. XYZ must come from the same subject.
            order = rng.permuted(subject_ids, axis=1)
            perm_vn3 = np.take_along_axis(D_vn3, order[:, :, None], axis=1)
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
        "schema": "ims-ssm-session-v2",
        "modelIdentity": ssm["modelIdentity"],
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
    tmpl_vtk = os.path.join(atlas_dir, "atlas_template.vtk")
    if node.sessionId() in _PROCS:
        raise hou.NodeError("Wait for the current solve before loading another model.")
    try:
        if not os.path.isfile(bin_path) or not os.path.isfile(tmpl_vtk):
            raise ValueError("Choose an atlas run containing ssm_modes.bin and atlas_template.vtk.")
        selected = load_ssm_model(atlas_dir)
    except (OSError, ValueError) as exc:
        _fail_surface(node, "atlas", exc)
        raise hou.NodeError(str(exc)) from exc

    # Restore saved session settings (Parallel Analysis + slider pose) if ssm_session.json exists
    sess_path = os.path.join(atlas_dir, "ssm_session.json")
    if os.path.isfile(sess_path):
        try:
            with open(sess_path, "r", encoding="utf-8") as f:
                sess = json.load(f)
            if sess.get("modelIdentity") != selected["modelIdentity"]:
                raise ValueError("Session settings belong to another model or lack model identity.")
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
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            _fail_surface(node, "atlas", exc)
            raise hou.NodeError(f"Cannot restore saved SSM settings: {exc}") from exc

    # Switch straight into interactive PCA Explorer (works with zero wired inputs)
    _set_parm_safe(node, "atlas_model_dir", atlas_dir)
    _set_parm_safe(node, "mode", "atlas")
    _set_parm_safe(node, "atlas_view", "pca")
    _surface_state(node, "atlas", "ready")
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
    """Validate the selected scans with all scans from each participant held out together."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    prev = node.evalParm("ssm_summary").strip() if node.parm("ssm_summary") else ""
    prev = prev.split("SSM Validation Triad", 1)[0].rstrip()
    try:
        bundle = load_atlas_bundle_from_disk(atlas_dir)
        scans, ids = select_validation_scans(bundle, _raw_design_rows(node))
        n_syn = int(node.evalParm("ssm_val_samples"))
        seed = int(node.evalParm("mc_seed"))
        triad = compute_ssm_validation_triad(
            scans, subject_ids=ids, n_specificity_samples=n_syn, seed=seed
        )
        csv_out = export_ssm_validation_csv(triad, os.path.join(atlas_dir, "ssm_validation_triad.csv"))
    except Exception as exc:
        _set_parm_safe(node, "ssm_summary", prev)
        _set_parm_safe(node, "status", f"SSM validation failed: {exc}")
        _msg(str(exc), hou.severityType.Warning)
        return
    rep = format_ssm_validation_report(triad)
    rep += (f"\n  {len(ids)} of {len(bundle['entries'])} scans included, "
            f"{len(set(ids))} participants (Subject ID).")
    _set_parm_safe(node, "ssm_summary", (prev + "\n\n" + rep).strip())
    _set_parm_safe(node, "status", f"Exported SSM Validation Triad -> {os.path.basename(csv_out)}")


def sync_atlas_ui(node, export_vtks=False, atlas_dir=None):
    """Update ssm_active_modes (hiding unused/noise Mode sliders) and ssm_summary from ssm_modes.bin."""
    atlas_dir = atlas_dir or _atlas_dir_for_node(node)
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
            tag = "KEEP" if mc_res["keep_mask"][m] else "FILTERED"
            lines.append(f"  Mode {m + 1}: {pct:5.1f}% var (cum {cum:5.1f}%, cutoff {cut:4.1f}%) [{tag}]")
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
    # Atlas and projection choose the solver automatically. All workflows can
    # set the target size and band width for the coarse-to-fine solver.
    resolution = node.parm("solver_res_mode").evalAsString() if mode == "pairwise" else "auto"
    if resolution == "dense":
        args.append("--dense")
    else:
        if resolution == "coarse_to_fine":
            args.append("--coarse-to-fine")
        for parm, flag in (("coarse_target", "--coarse-target"), ("band_rings", "--band-rings")):
            value = int(node.evalParm(parm))
            if value > 0:
                args += [flag, str(value)]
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
    if threads > 0:
        args += ["--threads", str(threads)]

    return args


def _build_pairwise_command(node, binary):
    out_dir = _mode_output_dir(node, "pairwise")
    os.makedirs(out_dir, exist_ok=True)
    in_dir = os.path.join(out_dir, "inputs")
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

    if any(not path.lower().endswith((".obj", ".vtk")) for path in (path_a, path_b)):
        raise hou.NodeError("The HDA needs VTK or OBJ inputs for pairwise morphs and correspondence QA.")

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

    # Require one unambiguous source of guide landmarks.
    has_landmarks = False
    lists_a, lists_b, _labels = _collect_multiparm_landmarks(node, geo_a, geo_b)
    if lists_a:
        lm_a = os.path.join(in_dir, "picked_a.pinned")
        lm_b = os.path.join(in_dir, "picked_b.pinned")
        write_pinned_landmarks(lm_a, lists_a)
        write_pinned_landmarks(lm_b, lists_b)
        cmd += ["--landmarks-a", lm_a, "--landmarks-b", lm_b]
        has_landmarks = True
    else:
        lm_a = node.evalParm("lm_file_a").strip()
        lm_b = node.evalParm("lm_file_b").strip()
        if bool(lm_a) != bool(lm_b):
            raise hou.NodeError("Supply both pairwise landmark files or clear both.")
        if not lm_a:
            # Retain the CLI's sidecar precedence even when input staging
            # copies meshes from different folders under new filenames.
            def pair_sidecar(path):
                stem = os.path.splitext(path)[0]
                return next((stem + ext for ext in (".pinned", ".mrk.json", ".fcsv")
                             if os.path.isfile(stem + ext)), "")
            lm_a, lm_b = pair_sidecar(path_a), pair_sidecar(path_b)
            if bool(lm_a) != bool(lm_b):
                raise hou.NodeError(
                    f"Found only one landmark sidecar ({lm_a or lm_b}). "
                    "Supply both pairwise landmark files or choose meshes without sidecars."
                )
        if lm_a and lm_b:
            cmd += ["--landmarks-a", os.path.abspath(os.path.expanduser(lm_a)),
                    "--landmarks-b", os.path.abspath(os.path.expanduser(lm_b))]
            has_landmarks = True

    p_supp = node.parm("supplement_auto_anchors")
    if has_landmarks and p_supp is not None and p_supp.eval() and node.parm("init_mode").evalAsString() == "auto":
        cmd.append("--supplement-auto-anchors")

    phi_file = node.evalParm("phi_file").strip()
    if phi_file:
        phi_file = os.path.abspath(os.path.expanduser(phi_file))
        if not os.path.isfile(phi_file):
            raise hou.NodeError(f"Missing homology map: {phi_file}")
        cmd += ["--phi", phi_file]

    # Morph export
    morph_mode = None
    if node.evalParm("export_morph"):
        n_frames = max(2, int(node.evalParm("morph_frames")))
        morph_mode = node.parm("morph_mode").evalAsString()
        cmd += ["--export-morph", str(n_frames), "--morph-mode", morph_mode]

    cmd += _common_solver_flags(node, "pairwise")
    cmd.append("--headless")

    # Both names are relative to data_dir. Match the CLI's same-folder
    # disambiguation when files share a stem (e.g. sample.obj and sample.vtk).
    stem_a, stem_b = os.path.splitext(name_a)[0], os.path.splitext(name_b)[0]
    if stem_a == stem_b:
        stem_a, stem_b = stem_a + "_A", stem_b + "_B"
    meta = {
        "mode": "pairwise",
        "stem_a": stem_a,
        "stem_b": stem_b,
        "exported_morph_mode": morph_mode,
        "path_a": os.path.join(data_dir, name_a),
        "path_b": os.path.join(data_dir, name_b),
        "out_dir": out_dir,
        "metrics_json": metrics_json,
    }
    with open(os.path.join(out_dir, ".ims_run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return cmd, out_dir, metrics_json


def _build_atlas_command(node, binary):
    out_dir = _mode_output_dir(node, "atlas")
    os.makedirs(out_dir, exist_ok=True)

    cohort_src = node.parm("cohort_source").evalAsString()
    n_subjects_hint = None
    subject_sources = {}
    subject_source_list = []
    manifest_has_landmarks = False
    if cohort_src == "inputs":
        inputs = [inp for inp in node.inputs() if inp is not None]
        if len(inputs) < 2:
            raise hou.NodeError(
                "Atlas mode with 'Wired Inputs' requires at least 2 SOP inputs."
            )
        n_subjects_hint = len(inputs)
        cohort_dir = os.path.join(out_dir, "cohort_inputs")
        os.makedirs(cohort_dir)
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
                        mpath, _, lm_path = cleaned.partition(",")
                        mpath = mpath.strip()
                        if not cleaned:
                            continue
                        if os.path.splitext(mpath)[1] not in _exts:
                            raise hou.NodeError(f"Expected one lowercase .vtk/.obj mesh path per manifest row: {ln}")
                        manifest_has_landmarks |= bool(lm_path.strip())
                        if not os.path.isabs(mpath) and base_dir:
                            mpath = os.path.join(base_dir, mpath)
                        mpath = os.path.abspath(mpath)
                        stem = os.path.splitext(os.path.basename(mpath))[0]
                        subject_sources[stem] = mpath
                        subject_source_list.append({"name": stem, "path": mpath})
            except OSError as exc:
                raise hou.NodeError(f"Cannot read cohort manifest: {exc}") from exc

    if any(not item["path"].lower().endswith((".obj", ".vtk")) for item in subject_source_list):
        raise hou.NodeError("Use VTK or OBJ meshes for the HDA cohort and correspondence QA.")
    with open(os.path.join(out_dir, "cohort_subject_sources.json"), "w", encoding="utf-8") as sf:
        json.dump({"by_name": subject_sources, "ordered": subject_source_list}, sf, indent=2)

    req_modes = int(node.evalParm("pca_modes"))
    if req_modes <= 0:
        # Auto: export all available N - 1 modes
        cli_pca_modes = max(1, n_subjects_hint - 1) if n_subjects_hint else 999
    elif n_subjects_hint is not None:
        cli_pca_modes = min(req_modes, max(1, n_subjects_hint - 1))
    else:
        cli_pca_modes = req_modes

    # Reject mixed pick and file sources before writing the manifest.
    per_idx, per_name, picked_groups = _collect_atlas_multiparm_landmarks(node, strict=True)
    lm_files_map = _collect_atlas_landmark_files(node, strict=not picked_groups)
    if manifest_has_landmarks and lm_files_map:
        raise hou.NodeError("Use either landmark paths in the cohort manifest or per-subject file fields.")
    if lm_files_map and len(subject_sources) != len(subject_source_list):
        raise hou.NodeError("Per-subject landmark fields require distinct mesh stems. Use a manifest for duplicate names.")
    has_cohort_landmarks = manifest_has_landmarks or any(
        _detect_sidecar_landmark_file(item["path"]) for item in subject_source_list
    )
    resolved_lm_paths = {}

    if picked_groups:
        lm_dir = cohort_dir if cohort_src == "inputs" else os.path.join(out_dir, "atlas_landmarks")
        os.makedirs(lm_dir, exist_ok=True)
        for si, item in enumerate(subject_source_list):
            sname = item["name"]
            lists = per_idx.get(si) or per_name.get(sname)
            if lists:
                p_pin = os.path.join(lm_dir, f"{sname}.pinned")
                write_pinned_landmarks(p_pin, lists)
                resolved_lm_paths[sname] = os.path.abspath(p_pin)
                has_cohort_landmarks = True
    elif lm_files_map:
        unknown = set(lm_files_map) - {item["name"] for item in subject_source_list}
        if unknown:
            raise hou.NodeError("Unknown cohort landmark subjects: " + ", ".join(sorted(unknown)))
        for item in subject_source_list:
            sname = item["name"]
            if sname in lm_files_map:
                resolved_lm_paths[sname] = lm_files_map[sname]
                has_cohort_landmarks = True

    if resolved_lm_paths and not (picked_groups and cohort_src == "inputs"):
        manifest_path = os.path.join(out_dir, "cohort_manifest.txt")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            mf.write("# Auto-generated by ImplicitMinimalSurfaces HDA\n")
            for item in subject_source_list:
                lmp = resolved_lm_paths.get(item["name"], "")
                if any(c in item["path"] or c in lmp for c in ',"[]\r\n'):
                    raise hou.NodeError("Manifest paths cannot contain commas, quotes, brackets or line breaks.")
                if lmp:
                    mf.write(f"{item['path']},{lmp}\n")
                else:
                    mf.write(f"{item['path']}\n")
        atlas_arg = manifest_path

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
    tmpl_lm = node.evalParm("atlas_template_lm_file").strip() if node.parm("atlas_template_lm_file") else ""
    if tmpl:
        # Bare filenames belong to the cohort, even if the host's working
        # directory happens to contain a different mesh with the same name.
        cmd += ["--template", os.path.abspath(os.path.expanduser(tmpl)) if os.path.dirname(tmpl) else tmpl]
        p_tmode = node.parm("atlas_template_mode")
        if p_tmode is not None and p_tmode.evalAsString() == "fixed":
            cmd.append("--fixed-template")
        if tmpl_lm:
            abs_tlm = os.path.abspath(os.path.expanduser(tmpl_lm))
            if not os.path.isfile(abs_tlm):
                raise hou.NodeError(f"Missing template landmark file: {abs_tlm}")
            cmd += ["--template-landmarks", abs_tlm]
            has_cohort_landmarks = True
    elif tmpl_lm:
        raise hou.NodeError("Select a template for the specified template landmarks.")

    p_supp = node.parm("supplement_auto_anchors")
    if has_cohort_landmarks and p_supp is not None and p_supp.eval() and node.parm("init_mode").evalAsString() == "auto":
        cmd.append("--supplement-auto-anchors")

    cmd += _common_solver_flags(node, "atlas")
    cmd.append("--headless")

    report_json = os.path.join(out_dir, "atlas_report.json")
    return cmd, out_dir, report_json


def _build_project_command(node, binary):
    out_dir = _mode_output_dir(node, "project")
    os.makedirs(out_dir, exist_ok=True)

    inputs = node.inputs()
    subj_file = node.evalParm("project_mesh_file").strip()
    if len(inputs) > 0 and inputs[0] is not None and not subj_file:
        in_dir = os.path.join(out_dir, "inputs")
        os.makedirs(in_dir, exist_ok=True)
        subj_path = os.path.join(in_dir, "project_subject.obj")
        write_geo_to_obj(inputs[0].geometry(), subj_path)
    elif subj_file and os.path.isfile(subj_file):
        subj_path = os.path.abspath(subj_file)
    else:
        raise hou.NodeError("Projection mode requires Input 0 or a Subject Mesh file.")

    atlas_dir = _atlas_dir_for_node(node)
    if not os.path.isfile(os.path.join(atlas_dir, "ssm_modes.bin")):
        raise hou.NodeError(f"No ssm_modes.bin found in Atlas Model Dir: {atlas_dir}")

    cmd = [
        binary,
        "--project-subject", subj_path,
        "--atlas-model", atlas_dir,
        "--output", out_dir,
    ]
    for parm, flag in (("project_template_lm", "--landmarks-a"),
                       ("project_subject_lm", "--landmarks-b")):
        path = node.evalParm(parm).strip()
        if path:
            path = os.path.abspath(os.path.expanduser(path))
            if not os.path.isfile(path):
                raise hou.NodeError(f"Missing projection landmark file: {path}")
            cmd += [flag, path]
    if (node.evalParm("project_subject_lm").strip() and node.evalParm("supplement_auto_anchors")
            and node.parm("init_mode").evalAsString() == "auto"):
        cmd.append("--supplement-auto-anchors")
    cmd += _common_solver_flags(node, "project")
    cmd.append("--headless")

    # Mirror sanitizeFilenameStem in src/atlas/atlas_report.cpp. The CLI uses
    # ASCII predicates on bytes and keeps the unsanitized name in the report.
    raw_stem = os.path.splitext(os.path.basename(subj_path))[0]
    stem = "".join(c if c.isalnum() or c in "_-." else "_" if c in " \t\n\r\v\f" else ""
                   for c in raw_stem if c.isascii()) or "subject"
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
        if not _is_curve_mode(node) and (node.evalParm("mesh_a_file").strip() or node.evalParm("mesh_b_file").strip()):
            return None
        inputs = [inp for inp in node.inputs()[:2] if inp is not None]
        if len(inputs) < 2:
            return None
    elif mode == "atlas":
        if not _is_curve_mode(node) and node.parm("cohort_source").evalAsString() != "inputs":
            return None
        inputs = [inp for inp in node.inputs() if inp is not None]
        if len(inputs) < 2:
            return None
    else:
        return None

    if _is_curve_mode(node):
        part_attr = _part_attrib_name(node)
        closure = _curve_closure_mode(node)
        lines = []
        problems = []
        ref_count = None
        ref_label = None
        for i, inp in enumerate(inputs):
            geo = inp.geometry()
            if geo is None or len(geo.points()) == 0:
                return f"Input {i} [{inp.name()}] is empty. Wire a valid polyline curve before solving."
            curves = extract_hou_curves(geo, part_attrib=part_attr, closure_mode=closure)
            if not curves:
                return f"Input {i} [{inp.name()}] has no polyline primitives (need >= 2 points per curve)."
            lines.append(f"In{i} [{inp.name()}]: {len(curves)} curve(s)")
            for c in curves:
                kind = "closed" if c["closed"] else "open"
                lines.append(f"  curve '{c['name']}': {len(c['points'])} pts ({kind})")
            if ref_count is None:
                ref_count = len(curves)
                ref_label = f"In{i} [{inp.name()}]"
            elif len(curves) != ref_count:
                problems.append(
                    f"Curve count mismatch: {ref_label} has {ref_count} curve(s), "
                    f"In{i} [{inp.name()}] has {len(curves)} curve(s)."
                )
        if not problems:
            lines.append(f"\nOK: All wired inputs have {ref_count} curve(s).")
            _set_parm_safe(node, "topology_report", "\n".join(lines))
            return None
        full_msg = "\n".join(problems) + "\n\n--- Curve Pre-Flight ---\n" + "\n".join(lines)
        _set_parm_safe(node, "topology_report", "\n".join(lines) + "\n\n" + "\n".join(problems))
        return full_msg

    if _is_multi_part(node):
        part_attr = _part_attrib_name(node)
        lines = []
        problems = []
        ref_parts = None
        ref_label = None
        for i, inp in enumerate(inputs):
            geo = inp.geometry()
            if geo is None or len(geo.points()) == 0:
                return f"Input {i} [{inp.name()}] is empty. Wire a valid surface mesh before solving."
            parts = extract_hou_geo_parts(geo, part_attrib=part_attr)
            if not parts:
                return f"Input {i} [{inp.name()}] has no polygon faces."
            lines.append(f"In{i} [{inp.name()}]: {len(parts)} part(s)")
            pmap = {}
            for pt in parts:
                st = analyze_mesh_topology_np(pt["points"], pt["faces"])
                pmap[pt["name"]] = st
                lines.append("  " + format_topology_line(f"part '{pt['name']}'", st))
                if st["non_manifold_edges"] > 0:
                    problems.append(
                        f"Non-manifold edges in In{i} [{inp.name()}] part '{pt['name']}' ({st['non_manifold_edges']})."
                    )
            if ref_parts is None:
                ref_parts = pmap
                ref_label = f"In{i} [{inp.name()}]"
            else:
                missing = sorted(set(ref_parts.keys()) - set(pmap.keys()))
                extra = sorted(set(pmap.keys()) - set(ref_parts.keys()))
                if missing or extra:
                    problems.append(
                        f"Part mismatch on In{i} [{inp.name()}] vs {ref_label}: "
                        + (f"missing={missing} " if missing else "")
                        + (f"extra={extra}" if extra else "")
                    )
                else:
                    for pname, rst in ref_parts.items():
                        st = pmap[pname]
                        if st["genus"] != rst["genus"]:
                            problems.append(
                                f"Genus mismatch on part '{pname}': {ref_label} has g={rst['genus']}, "
                                f"In{i} [{inp.name()}] has g={st['genus']}."
                            )
                        if st["boundary_loops"] != rst["boundary_loops"]:
                            problems.append(
                                f"Boundary mismatch on part '{pname}': {ref_label} has b={rst['boundary_loops']}, "
                                f"In{i} [{inp.name()}] has b={st['boundary_loops']}."
                            )
        if not problems:
            lines.append(f"\nOK: All wired inputs match across {len(ref_parts)} part(s).")
            _set_parm_safe(node, "topology_report", "\n".join(lines))
            return None
        full_msg = "\n".join(problems) + "\n\n--- Multi-Part Topology Pre-Flight ---\n" + "\n".join(lines)
        _set_parm_safe(node, "topology_report", "\n".join(lines) + "\n\n" + "\n".join(problems))
        return full_msg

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

    data = {}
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
                    body.append(f"QA Verdict: {qa.get('status', qa.get('verdict', verdict))}")
                    for r in qa.get("failures", []) + qa.get("warnings", []) + qa.get("reasons", []):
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
                    proj_dir = os.path.dirname(os.path.abspath(report_json))
                    meta_p = os.path.join(proj_dir, ".ims_run_meta.json")
                    if data.get("diagnosticOnly") is False and os.path.isfile(meta_p):
                        try:
                            with open(meta_p, "r", encoding="utf-8") as mf:
                                mdata = json.load(mf)
                            cls_p = os.path.join(mdata.get("atlas_dir", ""), "group_stats_export", "group_classifier.json")
                            if os.path.isfile(cls_p):
                                cls_res = score_projected_subject(
                                    checked_projection_scores(data), load_group_classifier(cls_p),
                                    model_identity=data["modelIdentity"],
                                )
                                if cls_res is not None:
                                    body.append(format_classification_report(cls_res))
                                    cls_out = os.path.join(proj_dir, f"{mdata.get('stem', 'subject')}_classification.json")
                                    with open(cls_out, "w", encoding="utf-8") as cf:
                                        json.dump(cls_res, cf, indent=2)
                        except Exception as exc:
                            body.append(f"Classification rejected: {exc}")
                if mode == "atlas" and isinstance(data.get("subjects"), list):
                    body.append("--- Per-Subject Correspondence QA ---")
                    for si, sq in enumerate(data["subjects"]):
                        qa_sub = sq.get("qa", {}) if isinstance(sq.get("qa"), dict) else {}
                        v_str = qa_sub.get("status", qa_sub.get("verdict", "UNKNOWN"))
                        phi_s = "EXACT" if sq.get("phiExact", True) else "DIFF"
                        body.append(
                            f"  [{si}] {sq.get('name', '?')}: "
                            f"slices={sq.get('slicesUnique', 0)}/{sq.get('slicesTotal', 0)}, "
                            f"invF={sq.get('invertedFaces', 0)}/{sq.get('totalFaces', 0)}, "
                            f"symDir={float(sq.get('symDirichlet', 0.0)):.3f}, "
                            f"Phi={phi_s} [{v_str}]"
                        )
        except Exception as exc:
            body.append(f"Cannot read the run report: {exc}")
            if rc == 0:
                verdict = "REPORT ERROR"

    if verdict == "PASS":
        try:
            rows = (data["subjects"] + data.get("initializationHistory", [])
                    if mode == "atlas" else [data])
            statuses = [r["qa"]["status"] for r in rows]
            if (not statuses or any(s not in ("PASS", "WARN", "FAIL") for s in statuses)):
                raise ValueError("Missing or unknown QA status")
            if data.get("diagnosticOnly") or "FAIL" in statuses:
                verdict = "DIAGNOSTIC ONLY"
            elif "WARN" in statuses:
                verdict = "WARN"
        except (KeyError, TypeError, ValueError):
            verdict = "REPORT ERROR"
    body[0] = f"Mode: {mode} | Exit: {rc} ({verdict}) | Elapsed: {elapsed:.1f}s"
    if report_json:
        body.append(f"Result folder: {os.path.dirname(report_json)}")
    if qa_lines:
        body.append("--- Log QA Lines ---")
        body.extend(qa_lines[-10:])
    return "\n".join(body), verdict


# ---------------------------------------------------------------------------
# Execution & Background Poller
# ---------------------------------------------------------------------------

def _build_multipart_pairwise_plan(node, binary):
    """Build per-part pairwise commands and a combine post_hook for Multi-Part Geometry Mode."""
    out_dir = _mode_output_dir(node, "pairwise")
    os.makedirs(out_dir, exist_ok=True)
    parts_in_root = os.path.join(out_dir, "inputs", "parts")
    parts_out_root = os.path.join(out_dir, "parts")
    os.makedirs(parts_in_root, exist_ok=True)
    os.makedirs(parts_out_root, exist_ok=True)

    inputs = node.inputs()
    geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
    geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None
    if geo_a is None or geo_b is None:
        raise hou.NodeError("Multi-Part Pairwise mode requires wired Input 0 (Mesh A) and Input 1 (Mesh B).")

    part_attr = _part_attrib_name(node)
    parts_a = extract_hou_geo_parts(geo_a, part_attrib=part_attr)
    parts_b = extract_hou_geo_parts(geo_b, part_attrib=part_attr)
    map_b = {p["name"]: p for p in parts_b}
    if not parts_a or set(p["name"] for p in parts_a) != set(map_b.keys()):
        raise hou.NodeError(
            f"Multi-Part mismatch: Input 0 has {[p['name'] for p in parts_a]}, "
            f"Input 1 has {[p['name'] for p in parts_b]}."
        )

    common_flags = _common_solver_flags(node, "pairwise")
    export_morph = bool(node.evalParm("export_morph"))
    n_frames = max(2, int(node.evalParm("morph_frames"))) if export_morph else 0
    morph_mode = node.parm("morph_mode").evalAsString() if export_morph else "linear"

    steps = []
    part_records = []
    for pa in parts_a:
        pname = pa["name"]
        sname = pa["safe_name"]
        pb = map_b[pname]
        p_in = os.path.join(parts_in_root, sname)
        p_out = os.path.join(parts_out_root, sname)
        os.makedirs(p_in, exist_ok=True)
        os.makedirs(p_out, exist_ok=True)

        path_a = os.path.join(p_in, "mesh_a.obj")
        path_b = os.path.join(p_in, "mesh_b.obj")
        write_mesh_arrays_to_obj(pa["points"], pa["faces"], path_a)
        write_mesh_arrays_to_obj(pb["points"], pb["faces"], path_b)

        p_metrics = os.path.join(p_out, "metrics.json")
        cmd = [binary, p_in, "mesh_a.obj", "mesh_b.obj", "--output", p_out, "--metrics-json", p_metrics]
        if export_morph:
            cmd += ["--export-morph", str(n_frames), "--morph-mode", morph_mode]
        cmd += common_flags
        cmd.append("--headless")

        steps.append({"label": pname, "cmd": cmd})
        part_records.append({
            "name": pname,
            "safe_name": sname,
            "out_dir": p_out,
            "metrics_json": p_metrics,
            "exported_morph_mode": morph_mode if export_morph else None,
            "path_a": path_a,
            "path_b": path_b,
            "stem_a": "mesh_a",
            "stem_b": "mesh_b",
        })

    report_json = os.path.join(out_dir, "metrics.json")

    def _post_combine():
        combine_pairwise_part_outputs(part_records, out_dir)

    return steps, out_dir, report_json, _post_combine


def _build_multipart_atlas_plan(node, binary):
    """Build per-part atlas commands and a joint GPA+PCA post_hook for Multi-Part Geometry Mode."""
    out_dir = _mode_output_dir(node, "atlas")
    os.makedirs(out_dir, exist_ok=True)

    cohort_src = node.parm("cohort_source").evalAsString()
    if cohort_src != "inputs":
        raise hou.NodeError(
            "Multi-Part Atlas mode requires Cohort Source = 'Wired Inputs' so each subject's parts can be split by attribute/components."
        )
    inputs = [inp for inp in node.inputs() if inp is not None]
    if len(inputs) < 2:
        raise hou.NodeError("Multi-Part Atlas mode requires at least 2 wired SOP inputs.")

    part_attr = _part_attrib_name(node)
    parts_cohort_root = os.path.join(out_dir, "cohort_inputs", "parts")
    parts_out_root = os.path.join(out_dir, "parts")
    os.makedirs(parts_cohort_root)
    os.makedirs(parts_out_root, exist_ok=True)

    # Extract and verify matching parts across all subjects
    subj_parts = []
    ref_part_names = None
    ref_safe_map = {}
    for i, inp in enumerate(inputs):
        safe_subj = "".join(c if (c.isalnum() or c in "_-") else "_" for c in inp.name())
        stem = f"{i:02d}_{safe_subj}"
        plist = extract_hou_geo_parts(inp.geometry(), part_attrib=part_attr)
        pmap = {p["name"]: p for p in plist}
        if ref_part_names is None:
            ref_part_names = [p["name"] for p in plist]
            ref_safe_map = {p["name"]: p["safe_name"] for p in plist}
        elif set(pmap.keys()) != set(ref_part_names):
            raise hou.NodeError(
                f"Multi-Part mismatch on Input {i} [{inp.name()}]: expected {ref_part_names}, got {sorted(pmap.keys())}."
            )
        subj_parts.append((stem, pmap))

    if not ref_part_names:
        raise hou.NodeError("No polygon parts found in wired inputs.")

    n_subj = len(inputs)
    req_modes = int(node.evalParm("pca_modes"))
    cli_pca_modes = max(1, n_subj - 1) if req_modes <= 0 else min(req_modes, max(1, n_subj - 1))
    atlas_iters = str(max(1, int(node.evalParm("atlas_iters"))))
    space_str = node.parm("atlas_space").evalAsString()
    is_form = (space_str == "form")
    p_aw = node.parm("atlas_workers")
    aw = max(0, int(p_aw.eval())) if p_aw is not None else 0
    p_es1 = node.parm("early_stop_iter1")
    es1 = bool(p_es1.eval()) if p_es1 is not None else False
    p_loo = node.parm("compute_loo")
    no_loo = (p_loo is not None and not bool(p_loo.eval()))
    common_flags = _common_solver_flags(node, "atlas")

    steps = []
    part_specs = []
    for pname in ref_part_names:
        sname = ref_safe_map[pname]
        p_cohort_dir = os.path.join(parts_cohort_root, sname)
        p_out_dir = os.path.join(parts_out_root, sname)
        os.makedirs(p_cohort_dir, exist_ok=True)
        os.makedirs(p_out_dir, exist_ok=True)

        for stem, pmap in subj_parts:
            pobj = os.path.join(p_cohort_dir, f"{stem}.obj")
            write_mesh_arrays_to_obj(pmap[pname]["points"], pmap[pname]["faces"], pobj)

        cmd = [
            binary,
            "--atlas", p_cohort_dir,
            "--output", p_out_dir,
            "--atlas-iters", atlas_iters,
            "--pca-modes", str(cli_pca_modes),
        ]
        if is_form:
            cmd.append("--form-space")
        if aw > 0:
            cmd += ["--atlas-workers", str(aw)]
        if es1:
            cmd.append("--early-stop-iter1")
        if no_loo:
            cmd.append("--no-loo")
        cmd += common_flags
        cmd.append("--headless")

        steps.append({"label": pname, "cmd": cmd})
        part_specs.append((pname, p_out_dir))

    p_inv = node.parm("multi_part_invert_procrustes")
    invert_proc = bool(p_inv.eval()) if p_inv is not None else True
    report_json = os.path.join(out_dir, "atlas_report.json")

    def _post_combine():
        build_joint_multipart_atlas(
            part_specs,
            out_dir,
            space="form" if is_form else "shape",
            invert_procrustes=invert_proc,
            export_modes=min(5, cli_pca_modes),
        )

    return steps, out_dir, report_json, _post_combine


def _legacy_surface_options(node):
    return (_is_curve_mode(node) or _is_multi_part(node)
            or bool(node.evalParm("extra_cli_args").strip()))


def reset_surface_options(kwargs):
    node = kwargs["node"]
    node.parm("geom_type").set("surface")
    node.parm("multi_part_mode").set(0)
    node.parm("extra_cli_args").set("")
    _bump_result_version(node)


def _surface_state(node, mode, state):
    node.setUserData("ims_state_" + mode, state)
    _clear_node_cache(node)
    _bump_result_version(node)


def _show_surface_output(node, mode):
    if _legacy_surface_options(node):
        return False
    return node.userData("ims_state_" + mode) in (None, "ready")


def _fail_surface(node, mode, error):
    _surface_state(node, mode, "failed")
    detail = error.instanceMessage() if isinstance(error, hou.Error) else str(error)
    _set_parm_safe(node, "status", "ERROR: " + detail.split("\n")[0])
    _set_parm_safe(node, "qa_report", detail)


def _finalize_surface(node, job, rc):
    mode = job["mode"]
    if job.get("cancelling"):
        _fail_surface(node, mode, "Cancelled. Any files from this attempt are for inspection only.")
        _set_parm_safe(node, "status", "Cancelled.")
        return
    elapsed = time.monotonic() - job["start"]
    summary, verdict = _summarize_run_output(mode, rc, job["log"], job["report"], elapsed)
    if (_mode_output_dir(node, mode) != job["out_dir"] or
            (mode == "atlas" and node.evalParm("atlas_model_dir").strip())):
        _fail_surface(node, mode, "Result selection changed during the solve. Review " + job["out_dir"])
        return
    _set_parm_safe(node, "status", f"{verdict} ({elapsed:.1f}s)")
    _set_parm_safe(node, "qa_report", summary)
    good = verdict in ("PASS", "WARN")
    if good and node.evalParm("autoload"):
        if mode == "pairwise":
            sync_playbar_to_morph(node)
        elif mode == "atlas":
            if sync_atlas_ui(node, export_vtks=True, atlas_dir=job["out_dir"]) is None:
                raise hou.NodeError("Cannot load the completed atlas at " + job["out_dir"])
    state = "ready" if node.evalParm("autoload") else "unloaded"
    _surface_state(node, mode, state if good else "failed")


def _poll_procs():
    for key, job in list(_PROCS.items()):
        proc = job["proc"]
        rc = proc.poll()
        if rc is None:
            continue
        # Retire first. An export or display error must not replay this job.
        _PROCS.pop(key)
        node = job["node"]
        try:
            if node.userData("ims_run_" + job["mode"]) != os.path.basename(job["out_dir"]):
                continue
            _finalize_surface(node, job, rc)
        except hou.ObjectWasDeleted:
            continue
        except Exception as exc:
            _fail_surface(node, job["mode"], exc)
    if not _PROCS and _CALLBACK_ON[0]:
        hou.ui.removeEventLoopCallback(_poll_procs)
        _CALLBACK_ON[0] = False


def _run_curve_solver(node, mode):
    """Run the pure-Python/NumPy elastic SRVF curve solver inside the HDA."""
    t0 = time.time()
    part_attr = _part_attrib_name(node)
    closure = _curve_closure_mode(node)
    n_samples = _curve_n_samples(node)
    log_file = _log_path(node, mode)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    if mode == "pairwise":
        inputs = node.inputs()
        geo_a = inputs[0].geometry() if len(inputs) > 0 and inputs[0] is not None else None
        geo_b = inputs[1].geometry() if len(inputs) > 1 and inputs[1] is not None else None
        if geo_a is None or geo_b is None:
            raise hou.NodeError("Curve Pairwise mode requires wired Input 0 and Input 1 polylines.")
        curves_a = extract_hou_curves(geo_a, part_attrib=part_attr, closure_mode=closure)
        curves_b = extract_hou_curves(geo_b, part_attrib=part_attr, closure_mode=closure)
        out_dir = _mode_output_dir(node, "pairwise")
        n_frames = max(2, int(node.evalParm("morph_frames"))) if node.parm("morph_frames") else 11
        allow_scale = bool(node.evalParm("morph_align_scale")) if node.parm("morph_align_scale") else False
        metrics = run_curve_pairwise(
            curves_a, curves_b, out_dir,
            n_samples=n_samples, n_morph_frames=n_frames, allow_scale=allow_scale,
        )
        elapsed = time.time() - t0
        lines = [
            f"[CURVE SRVF] Pairwise complete in {elapsed:.2f}s | curves={metrics['nCurves']} | samples/curve={n_samples}",
            f"  meanElasticDistance = {metrics['meanElasticDistance']:.6f}",
        ]
        for cm in metrics["curves"]:
            lines.append(
                f"  curve '{cm['name']}' ({'closed' if cm['closed'] else 'open'}): "
                f"elasticDist={cm['elasticDistance']:.6f}, reversed={cm['reversed']}, shift={cm['shift']}"
            )
        summary = "\n".join(lines)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(summary + "\n")
        _set_parm_safe(node, "status", f"PASS (Curve Pairwise, {elapsed:.2f}s)")
        _set_parm_safe(node, "qa_report", summary)
        _clear_node_cache(node)
        if node.evalParm("autoload"):
            sync_playbar_to_morph(node)
            _bump_result_version(node)
        return

    if mode == "atlas":
        inputs = [inp for inp in node.inputs() if inp is not None]
        if len(inputs) < 2:
            raise hou.NodeError("Curve Atlas & SSM mode requires at least 2 wired SOP inputs.")
        subject_curves = []
        for i, inp in enumerate(inputs):
            safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in inp.name())
            stem = f"{i:02d}_{safe_name}"
            clist = extract_hou_curves(inp.geometry(), part_attrib=part_attr, closure_mode=closure)
            subject_curves.append((stem, clist))
        out_dir = _mode_output_dir(node, "atlas")
        space = node.parm("atlas_space").evalAsString() if node.parm("atlas_space") else "shape"
        n_iters = max(1, int(node.evalParm("atlas_iters"))) if node.parm("atlas_iters") else 2
        model = run_curve_atlas(
            subject_curves, out_dir, n_samples=n_samples, space=space, n_iters=n_iters,
        )
        elapsed = time.time() - t0
        lines = [
            f"[CURVE SRVF] Atlas & SSM complete in {elapsed:.2f}s",
            f"  subjects={model['n_subjects']}, curves/subject={model['n_curves']}, "
            f"points={model['n_vertices']}, modes={model['n_modes']}, space={space}",
        ]
        for m_idx, vr in enumerate(model["explained_variance_ratio"][:6]):
            lines.append(f"  Mode {m_idx + 1}: {100.0 * vr:.1f}% var (cum {100.0 * model['cumulative_variance_ratio'][m_idx]:.1f}%)")
        summary = "\n".join(lines)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(summary + "\n")
        _set_parm_safe(node, "status", f"PASS (Curve Atlas, {elapsed:.2f}s)")
        _set_parm_safe(node, "qa_report", summary)
        _clear_node_cache(node)
        if node.evalParm("autoload"):
            sync_atlas_ui(node, export_vtks=False)
            _bump_result_version(node)
        return

    _msg(
        "Curve mode currently supports Pairwise Matching and Cohort Atlas & SSM.",
        hou.severityType.Warning,
    )


def _launch_background(job, cmd, options):
    node = job["node"]
    job["proc"] = subprocess.Popen(cmd, **options)
    _PROCS[node.sessionId()] = job
    _set_parm_safe(node, "status", f"Running {job['mode']} in background...")


def run_solver_button(kwargs):
    """Show expected setup errors in the UI without a Python callback traceback."""
    try:
        run_solver(kwargs)
    except hou.NodeError as exc:
        _msg(exc.instanceMessage(), hou.severityType.Warning)


def run_solver(kwargs):
    node = kwargs["node"]
    if node.sessionId() in _PROCS:
        _msg("A solve is already running on this node.", hou.severityType.Warning)
        return
    mode = node.parm("mode").evalAsString()
    _surface_state(node, mode, "pending")
    _set_parm_safe(node, "qa_report", "")
    try:
        if _legacy_surface_options(node):
            raise hou.NodeError("This saved configuration is unsupported. Choose Use Supported Surface Settings.")
        if mode == "atlas":
            _set_parm_safe(node, "ssm_summary", "")
            _set_parm_safe(node, "ssm_active_modes", 0)
            if node.evalParm("atlas_model_dir").strip():
                raise hou.NodeError("Clear Atlas Model Dir to build a new atlas, or use Load Saved SSM.")
        binary = _binary_path(node)
        _check_matcher(binary, node)
        _begin_surface_run(node, mode)
        problem = _preflight_wired_inputs(node, mode)
        if problem:
            raise hou.NodeError(problem)
        builder = {"pairwise": _build_pairwise_command, "atlas": _build_atlas_command,
                   "project": _build_project_command}[mode]
        cmd, out_dir, report = builder(node, binary)
        log_path = _log_path(node, mode)
        job = dict(node=node, mode=mode, start=time.monotonic(), log=log_path,
                   report=report, out_dir=out_dir)
        with open(log_path, "w", encoding="utf-8") as log:
            log.write("CMD: " + shlex.join(cmd) + "\n\n")
            log.flush()
            options = dict(stdout=log, stderr=subprocess.STDOUT, cwd=_work_dir(node))
            if node.evalParm("background") and hou.isUIAvailable():
                if not _CALLBACK_ON[0]:
                    hou.ui.addEventLoopCallback(_poll_procs)
                    _CALLBACK_ON[0] = True
                _launch_background(job, cmd, options)
                return
            _set_parm_safe(node, "status", f"Running {mode}...")
            rc = subprocess.run(cmd, **options).returncode
        _finalize_surface(node, job, rc)
    except Exception as exc:
        _fail_surface(node, mode, exc)
        raise


def cancel_solver(kwargs):
    node = kwargs["node"]
    job = _PROCS.get(node.sessionId())
    if job is None:
        _msg("No active background solve.", hou.severityType.Message)
        return
    if job["proc"].poll() is None:
        try:
            job["proc"].terminate()
        except OSError as exc:
            _set_parm_safe(node, "status", f"Could not cancel the running solve: {exc}")
            return
        job["cancelling"] = True
        _set_parm_safe(node, "status", "Waiting for solver to exit...")


def reload_result(kwargs):
    node = kwargs["node"]
    mode = node.parm("mode").evalAsString()
    if node.userData("ims_state_" + mode) in ("failed", "pending"):
        _msg("Only completed, accepted results can be reloaded.", hou.severityType.Warning)
        return
    _clear_node_cache(node)
    if mode == "pairwise":
        sync_playbar_to_morph(node)
    elif mode == "atlas" and sync_atlas_ui(node, export_vtks=False) is None:
        _fail_surface(node, mode, "Could not read the selected atlas.")
        return
    _surface_state(node, mode, "ready")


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
