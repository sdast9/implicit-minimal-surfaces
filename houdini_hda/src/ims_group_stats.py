"""Houdini HDA Wrapper for Group, Factorial, MANCOVA, Longitudinal & Scalar-Field Stats.

Delegates all pure-Python/NumPy math to `ims_stats_core.py` (bundled immediately
before this file in `build_hda.py`), while handling Houdini multiparm tables,
CSV import/export, hou.session caching, and viewport recook triggers.
"""

import csv
import os
import re
import numpy as np
import hou


# ---------------------------------------------------------------------------
# Cache & Parameter Helpers
# ---------------------------------------------------------------------------

def _gs_cache_key(node):
    return f"{node.path()}::group_stats_result"


def _group_inputs(node, files):
    """Keep design, model and analysis changes separate from display-only changes."""
    names = ("gs_design", "gs_factor_a_name", "gs_factor_b_name", "gs_cov_name",
             "gs_cov_allometry", "gs_longitudinal", "gs_target_field", "gs_k_modes",
             "gs_n_perms", "gs_alpha", "gs_seed", "gs_vertex_fwer", "gs_contrast_factor",
             "gs_level_a", "gs_level_b", "mc_enable", "ssm_active_modes")
    return (_atlas_dir_for_node(node), tuple(node.evalParm(name) for name in names),
            _raw_design_rows(node), tuple(os.stat(path).st_mtime_ns for path in files))


def get_cached_group_stats(node):
    cache = _cache()
    key = _gs_cache_key(node)
    if key in cache:
        files, inputs, result = cache[key]
        try:
            if inputs == _group_inputs(node, files):
                return result
        except (OSError, ValueError, csv.Error):
            pass
        cache.pop(key, None)
    return None


def _gs_factor_names(node):
    fa = node.evalParm("gs_factor_a_name").strip() if node.parm("gs_factor_a_name") else ""
    fb = node.evalParm("gs_factor_b_name").strip() if node.parm("gs_factor_b_name") else ""
    return (fa or "Factor A"), (fb or "Factor B")


def _gs_cov_name(node):
    cn = node.evalParm("gs_cov_name").strip() if node.parm("gs_cov_name") else ""
    return cn or "Covariate"


def _load_design_rows_from_csv(csv_path, factor_a_name="Factor A", factor_b_name="Factor B"):
    return load_design_rows_from_csv_core(csv_path, factor_a_name, factor_b_name)


def _raw_design_rows(node):
    """Read the selected design before matching or filling omitted scans."""
    src = node.parm("gs_source").evalAsString() if node.parm("gs_source") else "table"
    fa_name, fb_name = _gs_factor_names(node)
    cov_label = _gs_cov_name(node)

    ordered_raw = []
    if src == "csv":
        cpath = node.evalParm("gs_csv_path").strip() if node.parm("gs_csv_path") else ""
        cpath = os.path.abspath(os.path.expanduser(cpath)) if cpath else ""
        ordered_raw = load_design_rows_from_csv_core(cpath, fa_name, fb_name)
    else:
        n_mp = int(node.evalParm("gs_num_subjects")) if node.parm("gs_num_subjects") else 0
        for i in range(1, n_mp + 1):
            sname = node.evalParm(f"gs_subj_name{i}").strip() if node.parm(f"gs_subj_name{i}") else ""
            val_a = node.evalParm(f"gs_factor_a{i}").strip() if node.parm(f"gs_factor_a{i}") else ""
            val_b = node.evalParm(f"gs_factor_b{i}").strip() if node.parm(f"gs_factor_b{i}") else ""
            sid = node.evalParm(f"gs_subj_id{i}").strip() if node.parm(f"gs_subj_id{i}") else ""
            cov_raw = node.evalParm(f"gs_cov_val{i}").strip() if node.parm(f"gs_cov_val{i}") else ""
            inc = bool(node.evalParm(f"gs_include{i}")) if node.parm(f"gs_include{i}") else True
            covs = {}
            fv = _try_parse_float(cov_raw)
            if fv is not None:
                covs[cov_label] = fv
            ordered_raw.append({
                "name": sname,
                "factor_a": val_a,
                "factor_b": val_b,
                "subject_id": sid,
                "include": inc,
                "covariates": covs,
            })

    return ordered_raw


def _design_by_name(node):
    rows = _raw_design_rows(node)
    by_name = {row["name"]: row for row in rows}
    if len(by_name) != len(rows):
        raise ValueError("Duplicate scan name in subject table or CSV")
    return by_name


def _read_design_rows(node, subj_entries):
    """Match exact atlas scan names, including dots, in model order."""
    by_name = _design_by_name(node)

    matched = []
    for idx, ent in enumerate(subj_entries):
        nm = ent["name"]
        row = by_name.get(nm)
        if row is None:
            matched.append({
                "idx": idx, "name": nm,
                "factor_a": "", "factor_b": "", "subject_id": "",
                "include": False, "covariates": {},
            })
        else:
            matched.append({
                "idx": idx, "name": nm,
                "factor_a": row["factor_a"],
                "factor_b": row["factor_b"],
                "subject_id": row["subject_id"],
                "include": bool(row["include"]),
                "covariates": dict(row.get("covariates", {})),
            })
    return matched


def _write_rows_to_multiparm(node, rows):
    if node.parm("gs_num_subjects") is None:
        return
    cov_label = _gs_cov_name(node)
    # If rows have a single covariate name from CSV, adopt it as gs_cov_name
    for r in rows:
        if r.get("covariates"):
            first_c = next(iter(r["covariates"].keys()))
            if node.parm("gs_cov_name") is not None and not node.evalParm("gs_cov_name").strip():
                _set_parm_safe(node, "gs_cov_name", first_c)
                cov_label = first_c
            break

    node.parm("gs_num_subjects").set(len(rows))
    for i, r in enumerate(rows, start=1):
        _set_parm_safe(node, f"gs_subj_name{i}", r.get("name", ""))
        _set_parm_safe(node, f"gs_factor_a{i}", r.get("factor_a", ""))
        _set_parm_safe(node, f"gs_factor_b{i}", r.get("factor_b", ""))
        _set_parm_safe(node, f"gs_subj_id{i}", r.get("subject_id", ""))
        covs = r.get("covariates", {})
        cval = covs.get(cov_label)
        _set_parm_safe(node, f"gs_cov_val{i}", "" if cval is None else f"{cval:g}")
        _set_parm_safe(node, f"gs_include{i}", 1 if r.get("include", True) else 0)


def populate_group_table_button(kwargs):
    """Populate the in-HDA Group Stats multiparm table from the loaded Atlas cohort."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    entries = _get_subject_entries(node, atlas_dir)
    if not entries:
        _msg(f"No Atlas subjects found in {atlas_dir}. Run Atlas & SSM or Load Saved SSM first.",
             hou.severityType.Warning)
        return
    existing = _design_by_name(node)
    rows = []
    for e in entries:
        prev = existing.get(e["name"])
        rows.append({
            "name": e["name"],
            "factor_a": prev["factor_a"] if prev else "",
            "factor_b": prev["factor_b"] if prev else "",
            "subject_id": prev["subject_id"] if prev else "",
            "covariates": prev.get("covariates", {}) if prev else {},
            "include": prev["include"] if prev else True,
        })
    _write_rows_to_multiparm(node, rows)
    _set_parm_safe(node, "gs_source", "table")
    _msg(f"Populated {len(rows)} cohort subjects into the Group Stats table.")


def auto_tag_groups_button(kwargs):
    """Infer Factor A (and optional Factor B + Subject ID) from subject names or wired SOP attributes."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    entries = _get_subject_entries(node, atlas_dir)
    if not entries:
        _msg(f"No Atlas subjects found in {atlas_dir}.", hou.severityType.Warning)
        return

    existing = _design_by_name(node)
    two_way = (node.parm("gs_design") is not None and node.parm("gs_design").evalAsString() == "two_way")
    inputs = [inp for inp in node.inputs() if inp is not None]
    rows = []
    for idx, e in enumerate(entries):
        nm = e["name"]
        fa, fb, sid = "", "", ""
        if idx < len(inputs) and inputs[idx].geometry() is not None:
            g = inputs[idx].geometry()
            for aname in ("factor_a", "group"):
                if g.findGlobalAttrib(aname) is not None:
                    fa = str(g.attribValue(aname)).strip()
                    break
            for aname in ("factor_b", "maneuver", "condition"):
                if g.findGlobalAttrib(aname) is not None:
                    fb = str(g.attribValue(aname)).strip()
                    break
            for aname in ("subject_id", "patient_id"):
                if g.findGlobalAttrib(aname) is not None:
                    sid = str(g.attribValue(aname)).strip()
                    break

        if not fa:
            stem = os.path.splitext(nm)[0]
            stem_clean = re.sub(r"^\d+[_-]+", "", stem)
            toks = [t for t in re.split(r"[_\-\s]+", stem_clean) if t]
            if len(toks) >= 3 and two_way:
                fa, fb, sid = toks[0], toks[1], "_".join(toks[2:])
            elif len(toks) >= 2 and two_way:
                fa, fb = toks[0], toks[1]
            elif len(toks) >= 1:
                fa = re.sub(r"\d+$", "", toks[0]) or toks[0]

        previous = existing.get(nm, {})
        rows.append({
            "name": nm, "factor_a": fa, "factor_b": fb, "subject_id": previous.get("subject_id") or sid,
            "covariates": previous.get("covariates", {}), "include": previous.get("include", True),
        })

    _write_rows_to_multiparm(node, rows)
    _set_parm_safe(node, "gs_source", "table")
    _msg(f"Auto-tagged {len(rows)} subjects. Review and edit any Factor A / Factor B labels as needed.")


def import_group_csv_button(kwargs):
    """Import a CSV file into the in-HDA Group Stats multiparm table."""
    node = kwargs["node"]
    cpath = node.evalParm("gs_csv_path").strip() if node.parm("gs_csv_path") else ""
    if not cpath or not os.path.isfile(os.path.abspath(os.path.expanduser(cpath))):
        _msg("Specify a valid CSV file path in 'Group CSV File' first.", hou.severityType.Warning)
        return
    cpath = os.path.abspath(os.path.expanduser(cpath))
    fa_name, fb_name = _gs_factor_names(node)
    csv_rows = load_design_rows_from_csv_core(cpath, fa_name, fb_name)
    if not csv_rows:
        _msg(f"No valid subject rows found in {cpath}.", hou.severityType.Warning)
        return
    _write_rows_to_multiparm(node, csv_rows)
    _set_parm_safe(node, "gs_source", "table")
    _msg(f"Imported {len(csv_rows)} rows from {os.path.basename(cpath)} into the Group Stats table.")


def export_group_csv_button(kwargs):
    """Export the current in-HDA Group Stats table to a reusable CSV file."""
    node = kwargs["node"]
    atlas_dir = _atlas_dir_for_node(node)
    entries = _get_subject_entries(node, atlas_dir)
    if not entries:
        _msg(f"No Atlas subjects found in {atlas_dir}.", hou.severityType.Warning)
        return
    rows = _read_design_rows(node, entries)
    fa_name, fb_name = _gs_factor_names(node)
    cov_keys = sorted({k for r in rows for k in r.get("covariates", {}).keys()})
    out_path = os.path.join(atlas_dir, "group_design.csv")
    os.makedirs(atlas_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", fa_name, fb_name, "subject_id", "include"] + cov_keys)
        for r in rows:
            cvals = [r.get("covariates", {}).get(ck, "") for ck in cov_keys]
            w.writerow([r["name"], r["factor_a"], r["factor_b"], r["subject_id"], 1 if r["include"] else 0] + cvals)
    _set_parm_safe(node, "gs_csv_path", out_path)
    _msg(f"Exported group design table ({len(rows)} subjects) to:\n{out_path}")


# ---------------------------------------------------------------------------
# Main HDA Runner & Callbacks
# ---------------------------------------------------------------------------

def compute_group_stats(node):
    """Run complete Group / Factorial / MANCOVA / Longitudinal / Scalar-Field Stats and cache."""
    atlas_dir = _atlas_dir_for_node(node)
    _cache().pop(_gs_cache_key(node), None)
    bundle = load_atlas_bundle_from_disk(atlas_dir)
    tmpl, ssm, entries = bundle["tmpl"], bundle["ssm"], bundle["entries"]
    files = [os.path.join(atlas_dir, name) for name in ("atlas_template.vtk", "ssm_modes.bin", "atlas_report.json")]
    files.extend(entry["path"] for entry in entries)
    inputs = _group_inputs(node, files)

    design_mode = node.parm("gs_design").evalAsString() if node.parm("gs_design") else "one_way"
    is_two_way = (design_mode == "two_way")
    fa_name, fb_name = _gs_factor_names(node)

    all_rows = _read_design_rows(node, entries)
    rows_inc = [
        r for r in all_rows
        if r["include"] and r["factor_a"] and (not is_two_way or r["factor_b"])
    ]
    if len(rows_inc) < 4:
        raise RuntimeError(
            f"Need at least 4 included subjects with non-empty '{fa_name}'"
            + (f" and '{fb_name}'" if is_two_way else "")
            + " labels. Click 'Populate from Atlas' or check your CSV."
        )

    inc_indices = [r["idx"] for r in rows_inc]
    X_all = bundle["X_all"][inc_indices]

    # Gather complete numeric covariates present across all included rows
    cov_candidates = sorted({k for r in rows_inc for k in r.get("covariates", {}).keys()})
    covariates = {}
    for cn in cov_candidates:
        vals = [r.get("covariates", {}).get(cn) for r in rows_inc]
        if all(v is not None for v in vals):
            covariates[cn] = np.asarray(vals, dtype=np.float64)

    include_allometry = bool(node.evalParm("gs_cov_allometry")) if node.parm("gs_cov_allometry") else False
    longitudinal_on = bool(node.evalParm("gs_longitudinal")) if node.parm("gs_longitudinal") else False
    longitudinal_cov = None
    if longitudinal_on:
        longitudinal_cov = _gs_cov_name(node)
        if longitudinal_cov not in covariates:
            raise ValueError(f"Longitudinal analysis requires '{longitudinal_cov}' for each included scan.")

    target_field = node.parm("gs_target_field").evalAsString() if node.parm("gs_target_field") else "3d_shape"

    k_req = int(node.evalParm("gs_k_modes")) if node.parm("gs_k_modes") else 0
    k_use = min(k_req, ssm["nModes"]) if k_req > 0 else ssm["nModes"]
    if k_req <= 0 and node.evalParm("mc_enable"):
        k_use = min(k_use, int(node.evalParm("ssm_active_modes")))
    if k_use <= 0:
        raise ValueError("No retained modes for analysis. Check the model and filter or set PC Modes explicitly.")

    n_perms = max(99, int(node.evalParm("gs_n_perms")) if node.parm("gs_n_perms") else 1000)
    alpha = float(node.evalParm("gs_alpha")) if node.parm("gs_alpha") else 0.05
    do_fwer = bool(node.evalParm("gs_vertex_fwer")) if node.parm("gs_vertex_fwer") else False
    seed = int(node.evalParm("gs_seed")) if node.parm("gs_seed") else 42
    cf = node.parm("gs_contrast_factor").evalAsString() if node.parm("gs_contrast_factor") else "factor_a"
    la_req = node.evalParm("gs_level_a").strip() if node.parm("gs_level_a") else ""
    lb_req = node.evalParm("gs_level_b").strip() if node.parm("gs_level_b") else ""

    # Use the fitted bundle even when a different set of SOPs is currently wired.
    log_cs, raw_cs, cs_src = extract_log_centroid_sizes_standalone(entries, inc_indices, X_all)

    result = run_group_stats_core(
        X_all=X_all,
        tmpl_pts=tmpl["points"],
        tmpl_faces=tmpl["faces"],
        ssm=ssm,
        rows_inc=rows_inc,
        atlas_dir=atlas_dir,
        n_total=len(entries),
        design_mode=design_mode,
        factor_a_name=fa_name,
        factor_b_name=fb_name,
        k_modes=k_use,
        n_perms=n_perms,
        alpha=alpha,
        do_fwer=do_fwer,
        seed=seed,
        contrast_factor=cf,
        level_a_req=la_req,
        level_b_req=lb_req,
        covariates=covariates,
        include_allometry=include_allometry,
        longitudinal_cov=longitudinal_cov,
        target_field=target_field,
        log_cs=log_cs,
        raw_cs=raw_cs,
        cs_src=cs_src,
    )

    # Projection reads the classifier from this exact directory.
    cls_path = os.path.join(atlas_dir, "group_stats_export", "group_classifier.json")
    if result.get("classifier_artifact") is not None:
        save_group_classifier(result["classifier_artifact"], cls_path)
    elif os.path.isfile(cls_path):
        _msg("This comparison produced no classifier. Projection will still use the earlier file at "
             + cls_path, hou.severityType.Warning)

    _cache()[_gs_cache_key(node)] = (files, inputs, result)
    return result


def format_group_stats_report(res):
    return format_group_stats_report_core(res)


def run_group_stats_button(kwargs):
    """Button callback: run statistical comparison, update gs_report, and recook viewport."""
    node = kwargs["node"]
    try:
        res = compute_group_stats(node)
    except Exception as exc:
        _set_parm_safe(node, "gs_report", f"Error: {exc}")
        _msg(str(exc), hou.severityType.Warning)
        return
    _set_parm_safe(node, "gs_report", format_group_stats_report_core(res))
    if node.parm("atlas_view") is not None and node.parm("atlas_view").evalAsString() not in ("group_map", "group_morph"):
        _set_parm_safe(node, "atlas_view", "group_map")
    _bump_result_version(node)


def export_group_stats_button(kwargs):
    """Export group_stats_summary.csv, group_modes.csv, group_vertex_stats.vtk, level means & classifier."""
    node = kwargs["node"]
    res = get_cached_group_stats(node)
    if res is None:
        try:
            res = compute_group_stats(node)
        except Exception as exc:
            _msg(str(exc), hou.severityType.Warning)
            return

    out_dir = os.path.join(res["atlas_dir"], "group_stats_export")
    written = export_group_stats_bundle(res, out_dir)
    classifier = "group_classifier.json" if written["classifier_json"] else "No classifier generated"
    _set_parm_safe(node, "gs_report", format_group_stats_report_core(res))
    _msg(
        f"Exported Group Stats ({res['level_a']} vs {res['level_b']}) to:\n{out_dir}\n\n"
        f"- group_stats_summary.csv\n"
        f"- group_modes.csv\n"
        f"- group_vertex_stats.vtk\n"
        f"- {classifier}\n"
        f"- {len(res['level_means'])} per-level mean VTKs"
    )
