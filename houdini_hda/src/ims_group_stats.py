"""Statistical Group & 2-Way Factorial Comparison Engine for ImplicitMinimalSurfaces HDA.

Pure Python + NumPy (optional scipy fast-path for F survival function).
Supports:
- 1-Way (G >= 2 groups) and 2-Way Factorial (Factor A x Factor B) designs
- Automatic split-plot permutation when repeated Subject IDs are present
- Exact full-3V RRPP Procrustes ANOVA (via full-rank orthonormal score projection)
- Permutation Hotelling's T^2 (2 levels) / Pillai's trace MANOVA (G >= 3 levels)
- Mode-by-mode Welch's t / ANOVA + Hedges' g / eta^2 + BH-FDR & Bonferroni
- Regularized LDA with LOO-CV accuracy, ROC AUC, Mahalanobis D^2, permutation p, & 3D axis
- Localized vertex-wise 3D Hotelling's T^2 + signed normal diff + BH-FDR + optional max-T^2 FWER
- Centroid-size / allometry permutation ANOVA
- In-HDA multiparm table + CSV import/export + one-click CSV & VTK results export
"""

import csv
import json
import math
import os
import re
import numpy as np
import hou


# ---------------------------------------------------------------------------
# Pure-Python/NumPy Math Helpers (F-distribution SF & Benjamini-Hochberg FDR)
# ---------------------------------------------------------------------------

def _betacf(a, b, x):
    """Lentz's continued fraction for regularized incomplete beta function I_x(a, b)."""
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_scalar(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _f_sf_array(f_vals, df1, df2):
    """Exact upper-tail survival function P(F_{df1, df2} >= f_vals) for 1D array."""
    f = np.asarray(f_vals, dtype=np.float64)
    if df1 <= 0 or df2 <= 0:
        return np.ones_like(f)
    try:
        from scipy.stats import f as scipy_f
        out = scipy_f.sf(np.maximum(f, 0.0), df1, df2)
        return np.clip(np.asarray(out, dtype=np.float64), 0.0, 1.0)
    except Exception:
        pass
    out = np.ones_like(f)
    a = 0.5 * float(df2)
    b = 0.5 * float(df1)
    for i, fv in enumerate(f):
        if fv <= 0.0 or not math.isfinite(fv):
            out[i] = 1.0
        else:
            x = float(df2) / (float(df2) + float(df1) * float(fv))
            out[i] = min(1.0, max(0.0, _betainc_scalar(a, b, x)))
    return out


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR adjusted p-values (monotonic step-up)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros((0,), dtype=np.float64)
    order = np.argsort(p)
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = p_sorted * (float(m) / ranks)
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty_like(adj_sorted)
    out[order] = adj_sorted
    return out


# ---------------------------------------------------------------------------
# Design Table Parsing, Auto-Populate, Auto-Tag, and CSV I/O
# ---------------------------------------------------------------------------

def _gs_cache_key(node):
    return f"{node.path()}::group_stats_result"


def get_cached_group_stats(node):
    c = _cache()
    return c.get(_gs_cache_key(node))


def _set_cached_group_stats(node, result):
    _cache()[_gs_cache_key(node)] = result


def _gs_factor_names(node):
    fa = node.evalParm("gs_factor_a_name").strip() if node.parm("gs_factor_a_name") else ""
    fb = node.evalParm("gs_factor_b_name").strip() if node.parm("gs_factor_b_name") else ""
    return (fa or "Factor A"), (fb or "Factor B")


def _load_design_rows_from_csv(csv_path, factor_a_name="Factor A", factor_b_name="Factor B"):
    """Load subject factor rows from CSV. Flexible column name matching."""
    rows = []
    if not csv_path or not os.path.isfile(csv_path):
        return rows
    fa_l = factor_a_name.lower().strip()
    fb_l = factor_b_name.lower().strip()
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return rows
        fmap = {c.strip().lower(): c for c in reader.fieldnames if c}

        def _pick(cands):
            for c in cands:
                if c in fmap:
                    return fmap[c]
            return None

        col_subj = _pick(["subject", "subject_name", "name", "file", "mesh"])
        col_a = _pick([fa_l, "factor_a", "factora", "group", "group_a", "class", "condition"])
        col_b = _pick([fb_l, "factor_b", "factorb", "maneuver", "timepoint", "state", "factor2"])
        col_id = _pick(["subject_id", "subjectid", "patient_id", "id", "block"])
        col_inc = _pick(["include", "active", "use"])

        for rec in reader:
            sname = (rec.get(col_subj, "") if col_subj else "").strip()
            if not sname:
                continue
            val_a = (rec.get(col_a, "") if col_a else "").strip()
            val_b = (rec.get(col_b, "") if col_b else "").strip()
            sid = (rec.get(col_id, "") if col_id else "").strip()
            inc_raw = (rec.get(col_inc, "1") if col_inc else "1").strip().lower()
            inc = inc_raw not in ("0", "false", "no", "n", "f")
            rows.append({
                "name": sname,
                "factor_a": val_a,
                "factor_b": val_b,
                "subject_id": sid,
                "include": inc,
            })
    return rows


def _read_design_rows(node, subj_entries):
    """Resolve ordered per-subject design rows matched to atlas subj_entries."""
    src = node.parm("gs_source").evalAsString() if node.parm("gs_source") else "table"
    fa_name, fb_name = _gs_factor_names(node)

    by_name = {}
    ordered_raw = []
    if src == "csv":
        cpath = node.evalParm("gs_csv_path").strip() if node.parm("gs_csv_path") else ""
        cpath = os.path.abspath(os.path.expanduser(cpath)) if cpath else ""
        ordered_raw = _load_design_rows_from_csv(cpath, fa_name, fb_name)
    else:
        n_mp = int(node.evalParm("gs_num_subjects")) if node.parm("gs_num_subjects") else 0
        for i in range(1, n_mp + 1):
            sname = node.evalParm(f"gs_subj_name{i}").strip() if node.parm(f"gs_subj_name{i}") else ""
            val_a = node.evalParm(f"gs_factor_a{i}").strip() if node.parm(f"gs_factor_a{i}") else ""
            val_b = node.evalParm(f"gs_factor_b{i}").strip() if node.parm(f"gs_factor_b{i}") else ""
            sid = node.evalParm(f"gs_subj_id{i}").strip() if node.parm(f"gs_subj_id{i}") else ""
            inc = bool(node.evalParm(f"gs_include{i}")) if node.parm(f"gs_include{i}") else True
            ordered_raw.append({
                "name": sname,
                "factor_a": val_a,
                "factor_b": val_b,
                "subject_id": sid,
                "include": inc,
            })

    for r in ordered_raw:
        if r["name"]:
            by_name[r["name"]] = r
            by_name[os.path.splitext(r["name"])[0]] = r

    matched = []
    for idx, ent in enumerate(subj_entries):
        nm = ent["name"]
        stem = os.path.splitext(nm)[0]
        row = by_name.get(nm) or by_name.get(stem)
        if row is None and idx < len(ordered_raw) and not ordered_raw[idx]["name"]:
            row = ordered_raw[idx]
        if row is None:
            matched.append({
                "idx": idx, "name": nm,
                "factor_a": "", "factor_b": "", "subject_id": "", "include": False,
            })
        else:
            matched.append({
                "idx": idx, "name": nm,
                "factor_a": row["factor_a"],
                "factor_b": row["factor_b"],
                "subject_id": row["subject_id"],
                "include": bool(row["include"]),
            })
    return matched


def _write_rows_to_multiparm(node, rows):
    if node.parm("gs_num_subjects") is None:
        return
    node.parm("gs_num_subjects").set(len(rows))
    for i, r in enumerate(rows, start=1):
        _set_parm_safe(node, f"gs_subj_name{i}", r.get("name", ""))
        _set_parm_safe(node, f"gs_factor_a{i}", r.get("factor_a", ""))
        _set_parm_safe(node, f"gs_factor_b{i}", r.get("factor_b", ""))
        _set_parm_safe(node, f"gs_subj_id{i}", r.get("subject_id", ""))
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
    existing = {r["name"]: r for r in _read_design_rows(node, entries) if r.get("factor_a") or r.get("factor_b")}
    rows = []
    for e in entries:
        prev = existing.get(e["name"])
        rows.append({
            "name": e["name"],
            "factor_a": prev["factor_a"] if prev else "",
            "factor_b": prev["factor_b"] if prev else "",
            "subject_id": prev["subject_id"] if prev else "",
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

    two_way = (node.parm("gs_design") is not None and node.parm("gs_design").evalAsString() == "two_way")
    inputs = [inp for inp in node.inputs() if inp is not None]
    rows = []
    for idx, e in enumerate(entries):
        nm = e["name"]
        fa, fb, sid = "", "", ""
        # 1. Check wired SOP detail/prim attributes if present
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

        # 2. Fallback: split filename stem on '_' or '-'
        if not fa:
            stem = os.path.splitext(nm)[0]
            # Strip leading numeric ordering prefix like "00_"
            stem_clean = re.sub(r"^\d+[_-]+", "", stem)
            toks = [t for t in re.split(r"[_\-\s]+", stem_clean) if t]
            if len(toks) >= 3 and two_way:
                fa, fb, sid = toks[0], toks[1], "_".join(toks[2:])
            elif len(toks) >= 2 and two_way:
                fa, fb = toks[0], toks[1]
            elif len(toks) >= 1:
                fa = re.sub(r"\d+$", "", toks[0]) or toks[0]

        rows.append({
            "name": nm, "factor_a": fa, "factor_b": fb, "subject_id": sid, "include": True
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
    csv_rows = _load_design_rows_from_csv(cpath, fa_name, fb_name)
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
    out_path = os.path.join(atlas_dir, "group_design.csv")
    os.makedirs(atlas_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", fa_name, fb_name, "subject_id", "include"])
        for r in rows:
            w.writerow([r["name"], r["factor_a"], r["factor_b"], r["subject_id"], 1 if r["include"] else 0])
    _set_parm_safe(node, "gs_csv_path", out_path)
    _msg(f"Exported group design table ({len(rows)} subjects) to:\n{out_path}")


# ---------------------------------------------------------------------------
# RRPP Linear Model & Permutation Engine
# ---------------------------------------------------------------------------

def _orthonormal_basis(X, tol=1e-10):
    """Return thin orthonormal column basis Q for design matrix X (handles rank deficiency)."""
    if X.size == 0 or X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    rank = int(np.sum(s > tol * max(1.0, float(s[0]) if len(s) else 1.0)))
    return U[:, :rank]


def _one_hot(labels, levels):
    n = len(labels)
    M = np.zeros((n, len(levels)), dtype=np.float64)
    idx_map = {lv: j for j, lv in enumerate(levels)}
    for i, lv in enumerate(labels):
        if lv in idx_map:
            M[i, idx_map[lv]] = 1.0
    return M


def _build_factorial_matrices(labels_a, labels_b=None):
    """Build design matrices for 1-way (A) or 2-way (A, B, A:B) models."""
    n = len(labels_a)
    X0 = np.ones((n, 1), dtype=np.float64)
    lv_a = sorted(set(labels_a))
    Xa = _one_hot(labels_a, lv_a)[:, 1:] if len(lv_a) > 1 else np.zeros((n, 0), dtype=np.float64)
    if labels_b is None:
        return {"lv_a": lv_a, "X0": X0, "Xa": Xa}

    lv_b = sorted(set(labels_b))
    Xb = _one_hot(labels_b, lv_b)[:, 1:] if len(lv_b) > 1 else np.zeros((n, 0), dtype=np.float64)
    inter_cols = []
    for ja in range(Xa.shape[1]):
        for jb in range(Xb.shape[1]):
            inter_cols.append(Xa[:, ja] * Xb[:, jb])
    Xab = np.column_stack(inter_cols) if inter_cols else np.zeros((n, 0), dtype=np.float64)
    return {"lv_a": lv_a, "lv_b": lv_b, "X0": X0, "Xa": Xa, "Xb": Xb, "Xab": Xab}


def _ss_and_f(Y, Q_red, Q_full):
    """Exact Type II/marginal SS, df, F, and R^2 comparing Q_full vs Q_red on Y (N, P)."""
    n = Y.shape[0]
    df_red = Q_red.shape[1]
    df_full = Q_full.shape[1]
    df_eff = max(0, df_full - df_red)
    df_err = max(0, n - df_full)

    fit_red = Q_red @ (Q_red.T @ Y) if df_red > 0 else np.zeros_like(Y)
    fit_full = Q_full @ (Q_full.T @ Y) if df_full > 0 else np.zeros_like(Y)
    resid_red = Y - fit_red
    resid_full = Y - fit_full

    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    ss_red = float(np.sum(resid_red * resid_red))
    ss_err = float(np.sum(resid_full * resid_full))
    ss_eff = max(0.0, ss_red - ss_err)
    r2 = (ss_eff / ss_tot) if ss_tot > 1e-18 else 0.0
    if df_eff > 0 and df_err > 0 and ss_err > 1e-18:
        f_stat = (ss_eff / float(df_eff)) / (ss_err / float(df_err))
    else:
        f_stat = 0.0
    return {
        "ss": ss_eff, "ss_err": ss_err, "ss_tot": ss_tot,
        "df_eff": df_eff, "df_err": df_err, "r2": r2, "F": f_stat,
        "fit_red": fit_red, "resid_red": resid_red,
    }


def _make_perm_indices(n, n_perms, rng, perm_mode="free", subject_ids=None):
    """Generate (n_perms, n) permutation index arrays (free, whole_plot, or split_plot)."""
    perms = np.empty((n_perms, n), dtype=np.int32)
    if perm_mode == "free" or not subject_ids:
        for p in range(n_perms):
            perms[p] = rng.permutation(n)
        return perms

    # Group row indices by subject_id block
    blocks = {}
    for i, sid in enumerate(subject_ids):
        blocks.setdefault(sid, []).append(i)
    block_list = [np.asarray(idxs, dtype=np.int32) for idxs in blocks.values()]

    if perm_mode == "split_plot":
        # Permute observations strictly WITHIN each subject_id block
        base = np.arange(n, dtype=np.int32)
        for p in range(n_perms):
            arr = base.copy()
            for bl in block_list:
                if len(bl) > 1:
                    arr[bl] = bl[rng.permutation(len(bl))]
            perms[p] = arr
        return perms

    # whole_plot: permute entire subject_id blocks (grouped by equal block size)
    by_size = {}
    for bl in block_list:
        by_size.setdefault(len(bl), []).append(bl)
    base = np.arange(n, dtype=np.int32)
    for p in range(n_perms):
        arr = base.copy()
        for sz, bls in by_size.items():
            if len(bls) <= 1:
                continue
            order = rng.permutation(len(bls))
            for src_i, dst_i in enumerate(order):
                arr[bls[src_i]] = bls[dst_i]
        perms[p] = arr
    return perms


def _rrpp_term_test(Y, X_red, X_full, n_perms, rng, perm_mode="free", subject_ids=None):
    """Exact RRPP permutation test for a single linear-model term (works for 1D or ND Y)."""
    Y2 = Y[:, None] if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    Q_red = _orthonormal_basis(X_red)
    Q_full = _orthonormal_basis(X_full)
    obs = _ss_and_f(Y2, Q_red, Q_full)
    if obs["df_eff"] <= 0 or obs["df_err"] <= 0:
        return {
            "ss": obs["ss"], "r2": obs["r2"], "F": 0.0,
            "df_eff": obs["df_eff"], "df_err": obs["df_err"], "p_perm": 1.0,
        }

    fit_red = obs["fit_red"]
    resid_red = obs["resid_red"]
    f_obs = obs["F"]
    df_eff = float(obs["df_eff"])
    df_err = float(obs["df_err"])

    perms = _make_perm_indices(Y2.shape[0], n_perms, rng, perm_mode=perm_mode, subject_ids=subject_ids)
    ge_count = 0
    for p in range(n_perms):
        Yp = fit_red + resid_red[perms[p]]
        r_red = Yp - Q_red @ (Q_red.T @ Yp)
        r_full = Yp - Q_full @ (Q_full.T @ Yp)
        ss_r = float(np.sum(r_red * r_red))
        ss_e = float(np.sum(r_full * r_full))
        ss_ef = max(0.0, ss_r - ss_e)
        fp = (ss_ef / df_eff) / (ss_e / df_err) if ss_e > 1e-18 else 0.0
        if fp >= f_obs - 1e-12:
            ge_count += 1

    p_val = (1.0 + ge_count) / float(n_perms + 1)
    return {
        "ss": obs["ss"], "r2": obs["r2"], "F": f_obs,
        "df_eff": obs["df_eff"], "df_err": obs["df_err"], "p_perm": p_val,
    }


def _normalize_subject_ids(subject_ids, n):
    """Normalize Subject IDs so blanks map to unique per-scan IDs; report whether any ID repeats."""
    if not subject_ids or len(subject_ids) != n:
        return [f"__scan_{i}" for i in range(n)], False
    norm = [str(s).strip() if str(s).strip() else f"__scan_{i}" for i, s in enumerate(subject_ids)]
    return norm, (len(set(norm)) < n)


def _infer_contrast_perm_mode(labels, norm_sids):
    """Choose valid permutation scheme ('free', 'whole_plot', or 'split_plot') for a contrast.

    - 'free': every observation belongs to a distinct subject_id.
    - 'split_plot': at least one subject appears under >1 label (within-subject contrast);
      permute labels strictly within each subject block.
    - 'whole_plot': subjects repeat, and each subject has a single constant label
      (between-subject contrast); permute class assignments across whole subjects.
    """
    n = len(labels)
    if not norm_sids or len(norm_sids) != n or len(set(norm_sids)) == n:
        return "free"
    by_sid = {}
    for lbl, sid in zip(labels, norm_sids):
        by_sid.setdefault(sid, set()).add(lbl)
    if any(len(v) > 1 for v in by_sid.values()):
        return "split_plot"
    return "whole_plot"


def _permute_labels_array(labels_arr, norm_sids, perm_mode, rng):
    """Permute a 1D label array while respecting subject pairings ('free', 'split_plot', 'whole_plot')."""
    n = len(labels_arr)
    if perm_mode == "free" or not norm_sids:
        return labels_arr[rng.permutation(n)]

    blocks = {}
    for i, sid in enumerate(norm_sids):
        blocks.setdefault(sid, []).append(i)
    block_list = [np.asarray(idxs, dtype=np.int32) for idxs in blocks.values()]

    if perm_mode == "split_plot":
        out = labels_arr.copy()
        for bl in block_list:
            if len(bl) > 1:
                out[bl] = labels_arr[bl[rng.permutation(len(bl))]]
        return out

    # whole_plot: shuffle subject-level labels across subjects and broadcast to each subject's scans
    block_lbls = np.asarray([labels_arr[bl[0]] for bl in block_list], dtype=labels_arr.dtype)
    perm_lbls = block_lbls[rng.permutation(len(block_list))]
    out = np.empty_like(labels_arr)
    for b_i, bl in enumerate(block_list):
        out[bl] = perm_lbls[b_i]
    return out


def _run_procrustes_anova(Y_full, labels_a, labels_b, is_two_way, has_repeated, subject_ids, n_perms, rng):
    """Run 1-way or 2-way Type II RRPP Procrustes ANOVA (with automatic split-plot when repeated)."""
    norm_sids, any_rep = _normalize_subject_ids(subject_ids, len(labels_a))
    rep = bool(has_repeated or any_rep)
    if not is_two_way:
        mats = _build_factorial_matrices(labels_a)
        X0, Xa = mats["X0"], mats["Xa"]
        pm_a = _infer_contrast_perm_mode(labels_a, norm_sids) if rep else "free"
        res_a = _rrpp_term_test(
            Y_full, X0, np.hstack([X0, Xa]), n_perms, rng, perm_mode=pm_a, subject_ids=norm_sids
        )
        return {"terms": {"factor_a": res_a}, "perm_scheme": f"{pm_a}_rrpp"}

    mats = _build_factorial_matrices(labels_a, labels_b)
    X0, Xa, Xb, Xab = mats["X0"], mats["Xa"], mats["Xb"], mats["Xab"]
    X_a = np.hstack([X0, Xa])
    X_b = np.hstack([X0, Xb])
    X_ab_add = np.hstack([X0, Xa, Xb])
    X_full = np.hstack([X0, Xa, Xb, Xab])

    pm_a = _infer_contrast_perm_mode(labels_a, norm_sids) if rep else "free"
    pm_b = _infer_contrast_perm_mode(labels_b, norm_sids) if rep else "free"
    pm_i = "split_plot" if rep else "free"

    res_a = _rrpp_term_test(Y_full, X_b, X_ab_add, n_perms, rng, perm_mode=pm_a, subject_ids=norm_sids)
    res_b = _rrpp_term_test(Y_full, X_a, X_ab_add, n_perms, rng, perm_mode=pm_b, subject_ids=norm_sids)
    res_i = _rrpp_term_test(Y_full, X_ab_add, X_full, n_perms, rng, perm_mode=pm_i, subject_ids=norm_sids)
    return {
        "terms": {"factor_a": res_a, "factor_b": res_b, "interaction": res_i},
        "perm_scheme": "split_plot_repeated" if rep else "type2_rrpp",
    }


# ---------------------------------------------------------------------------
# Multivariate PC Test (Hotelling's T^2 / Pillai's Trace) & Mode-by-Mode Tests
# ---------------------------------------------------------------------------

def _hotelling_t2_stat(Z, mask_a, mask_b):
    Za = Z[mask_a]
    Zb = Z[mask_b]
    na, nb = len(Za), len(Zb)
    k = Z.shape[1]
    if na < 2 or nb < 2 or k == 0:
        return 0.0
    diff = Zb.mean(axis=0) - Za.mean(axis=0)
    ca = Za - Za.mean(axis=0, keepdims=True)
    cb = Zb - Zb.mean(axis=0, keepdims=True)
    S = (ca.T @ ca + cb.T @ cb) / float(na + nb - 2)
    tr_scale = float(np.trace(S)) / float(k) if k > 0 else 1.0
    ridge = (1e-6 * max(tr_scale, 1e-12)) if (na + nb - 2 > k) else (0.05 * max(tr_scale, 1e-12))
    S_reg = S + ridge * np.eye(k)
    try:
        sol = np.linalg.solve(S_reg, diff)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(S_reg) @ diff
    return float((na * nb) / float(na + nb) * float(diff @ sol))


def _pillai_trace_stat(Z, labels, levels):
    n, k = Z.shape
    if n <= len(levels) or k == 0 or len(levels) < 2:
        return 0.0
    mu = Z.mean(axis=0, keepdims=True)
    T = (Z - mu).T @ (Z - mu)
    H = np.zeros((k, k), dtype=np.float64)
    for lv in levels:
        m = np.array([x == lv for x in labels], dtype=bool)
        ng = int(np.sum(m))
        if ng == 0:
            continue
        dg = Z[m].mean(axis=0, keepdims=True) - mu
        H += float(ng) * (dg.T @ dg)
    tr_scale = float(np.trace(T)) / float(k)
    T_reg = T + (1e-6 * max(tr_scale, 1e-12)) * np.eye(k)
    try:
        mat = np.linalg.solve(T_reg, H)
    except np.linalg.LinAlgError:
        mat = np.linalg.pinv(T_reg) @ H
    return float(np.clip(np.trace(mat), 0.0, float(min(k, len(levels) - 1))))


def _multivariate_pc_test(Z_k, labels, n_perms, rng, subject_ids=None):
    levels = sorted(set(labels))
    n = len(labels)
    if len(levels) < 2 or Z_k.shape[1] == 0:
        return {"method": "none", "stat": 0.0, "p_perm": 1.0, "k_modes": Z_k.shape[1], "perm_scheme": "free"}
    norm_sids, _ = _normalize_subject_ids(subject_ids, n)
    perm_mode = _infer_contrast_perm_mode(labels, norm_sids)

    if len(levels) == 2:
        la, lb = levels[0], levels[1]
        y_arr = np.array([1 if x == lb else 0 for x in labels], dtype=np.int32)
        obs = _hotelling_t2_stat(Z_k, y_arr == 0, y_arr == 1)
        ge = 0
        valid_p = 0
        for _ in range(n_perms):
            yp = _permute_labels_array(y_arr, norm_sids, perm_mode, rng)
            if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
                continue
            valid_p += 1
            p_stat = _hotelling_t2_stat(Z_k, yp == 0, yp == 1)
            if p_stat >= obs - 1e-12:
                ge += 1
        return {
            "method": "Hotelling T^2", "stat": obs,
            "p_perm": (1.0 + ge) / float(valid_p + 1),
            "k_modes": Z_k.shape[1], "perm_scheme": perm_mode,
        }

    lbl_arr = np.asarray(labels, dtype=object)
    obs = _pillai_trace_stat(Z_k, labels, levels)
    ge = 0
    for _ in range(n_perms):
        perm_lbls = _permute_labels_array(lbl_arr, norm_sids, perm_mode, rng).tolist()
        if _pillai_trace_stat(Z_k, perm_lbls, levels) >= obs - 1e-12:
            ge += 1
    return {
        "method": "Pillai Trace", "stat": obs,
        "p_perm": (1.0 + ge) / float(n_perms + 1),
        "k_modes": Z_k.shape[1], "perm_scheme": perm_mode,
    }


def _mode_by_mode_tests(Z_k, labels_primary, labels_a, labels_b, is_two_way, has_repeated, subject_ids, n_perms, rng):
    """Per-mode univariate tests with BH-FDR & Bonferroni (plus 2-way term F/p if active)."""
    n, k = Z_k.shape
    levels = sorted(set(labels_primary))
    rows = []
    if k == 0 or len(levels) < 2:
        return rows

    norm_sids, any_rep = _normalize_subject_ids(subject_ids, n)
    rep = bool(has_repeated or any_rep)
    pm_prim = _infer_contrast_perm_mode(labels_primary, norm_sids) if rep else "free"

    raw_ps = []
    if len(levels) == 2:
        y_arr = np.array([1 if x == levels[1] else 0 for x in labels_primary], dtype=np.int32)
        ma = (y_arr == 0)
        mb = (y_arr == 1)
        na, nb = int(np.sum(ma)), int(np.sum(mb))
        perm_y = [_permute_labels_array(y_arr, norm_sids, pm_prim, rng) for _ in range(n_perms)]
        for m in range(k):
            col = Z_k[:, m]
            xa, xb = col[ma], col[mb]
            va = float(np.var(xa, ddof=1)) if na > 1 else 0.0
            vb = float(np.var(xb, ddof=1)) if nb > 1 else 0.0
            se = math.sqrt(va / max(1, na) + vb / max(1, nb))
            t_obs = float((xb.mean() - xa.mean()) / se) if se > 1e-18 else 0.0
            sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(1, na + nb - 2))
            d = float((xb.mean() - xa.mean()) / sp) if sp > 1e-18 else 0.0
            j_corr = 1.0 - 3.0 / max(1.0, 4.0 * (na + nb) - 9.0)
            hedges_g = d * j_corr

            ge = 0
            valid_p = 0
            abs_t = abs(t_obs)
            for yp in perm_y:
                pa, pb = col[yp == 0], col[yp == 1]
                pna, pnb = len(pa), len(pb)
                if pna < 2 or pnb < 2:
                    continue
                valid_p += 1
                pva = float(np.var(pa, ddof=1))
                pvb = float(np.var(pb, ddof=1))
                pse = math.sqrt(pva / pna + pvb / pnb)
                pt = abs(float((pb.mean() - pa.mean()) / pse)) if pse > 1e-18 else 0.0
                if pt >= abs_t - 1e-12:
                    ge += 1
            p_perm = (1.0 + ge) / float(valid_p + 1)
            raw_ps.append(p_perm)
            rows.append({
                "mode": m + 1, "test": "Welch t", "stat": t_obs,
                "effect_name": "Hedges g", "effect": hedges_g,
                "p_perm": p_perm,
            })
    else:
        mats = _build_factorial_matrices(labels_primary)
        X0, Xa = mats["X0"], mats["Xa"]
        for m in range(k):
            r = _rrpp_term_test(
                Z_k[:, m], X0, np.hstack([X0, Xa]), n_perms, rng, perm_mode=pm_prim, subject_ids=norm_sids
            )
            raw_ps.append(r["p_perm"])
            rows.append({
                "mode": m + 1, "test": "1-Way F", "stat": r["F"],
                "effect_name": "eta^2", "effect": r["r2"],
                "p_perm": r["p_perm"],
            })

    fdr = _bh_fdr(raw_ps)
    for m, r in enumerate(rows):
        r["p_fdr"] = float(fdr[m])
        r["p_bonf"] = float(min(1.0, raw_ps[m] * k))

    if is_two_way and labels_b is not None:
        mats2 = _build_factorial_matrices(labels_a, labels_b)
        X0, Xa, Xb, Xab = mats2["X0"], mats2["Xa"], mats2["Xb"], mats2["Xab"]
        X_a = np.hstack([X0, Xa])
        X_b = np.hstack([X0, Xb])
        X_ab_add = np.hstack([X0, Xa, Xb])
        X_full = np.hstack([X0, Xa, Xb, Xab])
        pm_a = _infer_contrast_perm_mode(labels_a, norm_sids) if rep else "free"
        pm_b = _infer_contrast_perm_mode(labels_b, norm_sids) if rep else "free"
        pm_i = "split_plot" if rep else "free"
        for m, r in enumerate(rows):
            col = Z_k[:, m]
            ra = _rrpp_term_test(col, X_b, X_ab_add, n_perms, rng, perm_mode=pm_a, subject_ids=norm_sids)
            rb = _rrpp_term_test(col, X_a, X_ab_add, n_perms, rng, perm_mode=pm_b, subject_ids=norm_sids)
            ri = _rrpp_term_test(col, X_ab_add, X_full, n_perms, rng, perm_mode=pm_i, subject_ids=norm_sids)
            r["tw_fa_F"] = ra["F"]
            r["tw_fa_p"] = ra["p_perm"]
            r["tw_fb_F"] = rb["F"]
            r["tw_fb_p"] = rb["p_perm"]
            r["tw_int_F"] = ri["F"]
            r["tw_int_p"] = ri["p_perm"]

    return rows


# ---------------------------------------------------------------------------
# Supervised Regularized LDA (LOO/LOSO-CV Accuracy, AUC, Mahalanobis D^2, 3D Axis)
# ---------------------------------------------------------------------------

def _fit_reg_lda_binary(Za, Zb, shrink=0.10):
    na, nb = len(Za), len(Zb)
    k = Za.shape[1]
    mu_a = Za.mean(axis=0)
    mu_b = Zb.mean(axis=0)
    ca = Za - mu_a[None, :]
    cb = Zb - mu_b[None, :]
    Sw = (ca.T @ ca + cb.T @ cb) / float(max(1, na + nb - 2))
    tr_s = float(np.trace(Sw)) / float(max(1, k))
    Sw_reg = (1.0 - shrink) * Sw + shrink * max(tr_s, 1e-12) * np.eye(k)
    diff = mu_b - mu_a
    try:
        w = np.linalg.solve(Sw_reg, diff)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sw_reg) @ diff
    d2 = max(0.0, float(diff @ w))
    w_norm = float(np.linalg.norm(w))
    w_unit = (w / w_norm) if w_norm > 1e-18 else np.zeros_like(w)
    thresh = 0.5 * float((mu_a + mu_b) @ w_unit)
    return w_unit, thresh, d2, mu_a, mu_b


def _roc_auc_binary(scores, y_bin):
    """Exact ROC AUC via Mann-Whitney rank sum (y_bin in {0, 1})."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.int32)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def _binary_lda_analysis(Z_k, mask_a, mask_b, modes_k, n_perms, rng, subject_ids=None):
    """Subject-aware LOO/LOSO-CV Regularized LDA + restricted permutation p-value + 3D axis."""
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    na, nb = len(idx_a), len(idx_b)
    k = Z_k.shape[1]
    if na < 2 or nb < 2 or k == 0:
        return {
            "valid": False, "loo_acc": 0.0, "loo_auc": 0.5,
            "mahalanobis_d2": 0.0, "p_perm": 1.0, "axis_3d": None,
            "cv_scheme": "LOO-CV", "n_cv_folds": 0, "perm_scheme": "free",
        }

    idx_all = np.concatenate([idx_a, idx_b])
    Z_sub = Z_k[idx_all]
    y_sub = np.concatenate([np.zeros(na, dtype=np.int32), np.ones(nb, dtype=np.int32)])
    n_sub = len(y_sub)

    norm_all, _ = _normalize_subject_ids(subject_ids, len(Z_k))
    sub_sids = [norm_all[i] for i in idx_all]

    # Group contrast scans by Subject ID so all scans of a person are held out together (LOSO-CV)
    fold_map = {}
    for i, sid in enumerate(sub_sids):
        fold_map.setdefault(sid, []).append(i)
    folds = [np.asarray(idxs, dtype=np.int32) for idxs in fold_map.values()]
    is_grouped_cv = (len(folds) < n_sub)
    cv_scheme = "LOSO-CV" if is_grouped_cv else "LOO-CV"

    w_unit, _, d2_obs, mu_a, mu_b = _fit_reg_lda_binary(Z_sub[y_sub == 0], Z_sub[y_sub == 1])

    # Leave-One-Subject-Out (or Leave-One-Out when each scan is a distinct subject) CV
    loo_scores = np.zeros((n_sub,), dtype=np.float64)
    loo_preds = np.zeros((n_sub,), dtype=np.int32)
    for fold_idx in folds:
        keep = np.ones((n_sub,), dtype=bool)
        keep[fold_idx] = False
        yt = y_sub[keep]
        Zt = Z_sub[keep]
        if np.sum(yt == 0) < 1 or np.sum(yt == 1) < 1:
            loo_scores[fold_idx] = 0.0
            loo_preds[fold_idx] = 0
            continue
        wi, ti, _, _, _ = _fit_reg_lda_binary(Zt[yt == 0], Zt[yt == 1])
        sc = Z_sub[fold_idx] @ wi
        loo_scores[fold_idx] = sc
        loo_preds[fold_idx] = (sc >= ti).astype(np.int32)

    loo_acc = float(np.mean(loo_preds == y_sub))
    loo_auc = _roc_auc_binary(loo_scores, y_sub)

    # Subject-aware permutation test on Mahalanobis D^2 (refit LDA per shuffle)
    perm_mode = _infer_contrast_perm_mode(y_sub.tolist(), sub_sids)
    n_p = min(int(n_perms), 2000)
    ge = 0
    valid_p = 0
    for _ in range(n_p):
        yp = _permute_labels_array(y_sub, sub_sids, perm_mode, rng)
        if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
            continue
        valid_p += 1
        _, _, d2_p, _, _ = _fit_reg_lda_binary(Z_sub[yp == 0], Z_sub[yp == 1])
        if d2_p >= d2_obs - 1e-12:
            ge += 1
    p_perm = (1.0 + ge) / float(valid_p + 1)

    # Project unit discriminant vector back to 3D mesh space, scaled to projected A->B separation
    proj_sep = float((mu_b - mu_a) @ w_unit)
    axis_pc = proj_sep * w_unit
    axis_3d = np.tensordot(axis_pc, modes_k[:k], axes=([0], [0]))  # (V, 3)

    return {
        "valid": True,
        "loo_acc": loo_acc,
        "loo_auc": loo_auc,
        "cv_scheme": cv_scheme,
        "n_cv_folds": len(folds),
        "perm_scheme": perm_mode,
        "mahalanobis_d2": d2_obs,
        "p_perm": p_perm,
        "axis_3d": axis_3d,
        "w_unit": w_unit.tolist(),
    }


# ---------------------------------------------------------------------------
# Vertex-Wise 3D Surface Testing (Mean Diff, Signed Normal, Hotelling's T^2)
# ---------------------------------------------------------------------------

def _compute_vertex_normals(pts, faces):
    """Area-weighted unit vertex normals for a triangulated surface (V, 3)."""
    V = np.asarray(pts, dtype=np.float64)
    F = _faces_as_tri_array(faces)
    n_v = len(V)
    vn = np.zeros((n_v, 3), dtype=np.float64)
    if len(F) == 0:
        return vn
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(lens > 1e-18, vn / np.maximum(lens, 1e-18), 0.0)


def _vertex_hotelling_t2(X_a, X_b):
    """Vectorized 3D two-sample Hotelling's T^2 across all V vertices simultaneously.

    X_a: (na, V, 3), X_b: (nb, V, 3) -> returns T^2 (V,)
    """
    na, n_v, _ = X_a.shape
    nb = X_b.shape[0]
    if na < 2 or nb < 2 or n_v == 0:
        return np.zeros((n_v,), dtype=np.float64)
    mu_a = X_a.mean(axis=0)  # (V, 3)
    mu_b = X_b.mean(axis=0)
    diff = mu_b - mu_a
    ca = X_a - mu_a[None, :, :]
    cb = X_b - mu_b[None, :, :]
    # Pooled covariance per vertex: (V, 3, 3)
    S = (np.einsum("nvi,nvj->vij", ca, ca) + np.einsum("nvi,nvj->vij", cb, cb)) / float(na + nb - 2)
    tr = np.maximum(np.trace(S, axis1=1, axis2=2) / 3.0, 1e-12)
    ridge = 1e-5 * tr
    S[:, 0, 0] += ridge
    S[:, 1, 1] += ridge
    S[:, 2, 2] += ridge
    sol = np.linalg.solve(S, diff[..., None])[..., 0]  # (V, 3)
    t2 = ((na * nb) / float(na + nb)) * np.sum(diff * sol, axis=1)
    return np.maximum(0.0, t2)


def _vertex_wise_contrast(X_all, mask_a, mask_b, tmpl_pts, tmpl_faces, alpha, do_fwer, n_perms, rng, subject_ids=None):
    """Compute localized vertex-wise difference, signed normal offset, Hotelling's T^2, FDR & FWER."""
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)
    X_a = X_all[idx_a]
    X_b = X_all[idx_b]
    na, nb = len(X_a), len(X_b)
    n_v = X_all.shape[1]

    mean_a = X_a.mean(axis=0) if na > 0 else tmpl_pts.copy()
    mean_b = X_b.mean(axis=0) if nb > 0 else tmpl_pts.copy()
    diff_vec = mean_b - mean_a
    diff_mm = np.linalg.norm(diff_vec, axis=1)
    normals = _compute_vertex_normals(tmpl_pts, tmpl_faces)
    signed_mm = np.sum(diff_vec * normals, axis=1)

    t2 = _vertex_hotelling_t2(X_a, X_b)
    df1 = 3
    df2 = na + nb - 4
    if df2 >= 1 and (na + nb - 2) > 0:
        f_vals = (float(df2) / float(df1 * (na + nb - 2))) * t2
        p_raw = _f_sf_array(f_vals, df1, df2)
    else:
        p_raw = np.ones((n_v,), dtype=np.float64)

    p_fdr = _bh_fdr(p_raw)
    p_fwer = None
    if do_fwer and na >= 2 and nb >= 2:
        idx_all = np.concatenate([idx_a, idx_b])
        X_sub = X_all[idx_all]
        y_sub = np.concatenate([np.zeros(na, dtype=np.int32), np.ones(nb, dtype=np.int32)])
        norm_all, _ = _normalize_subject_ids(subject_ids, len(X_all))
        sub_sids = [norm_all[i] for i in idx_all]
        perm_mode = _infer_contrast_perm_mode(y_sub.tolist(), sub_sids)

        n_fp = min(int(n_perms), 500)
        max_t2_list = []
        for _ in range(n_fp):
            yp = _permute_labels_array(y_sub, sub_sids, perm_mode, rng)
            if int(np.sum(yp == 0)) < 2 or int(np.sum(yp == 1)) < 2:
                continue
            t2_p = _vertex_hotelling_t2(X_sub[yp == 0], X_sub[yp == 1])
            max_t2_list.append(float(np.max(t2_p)) if len(t2_p) else 0.0)
        if max_t2_list:
            max_t2 = np.asarray(max_t2_list, dtype=np.float64)
            p_fwer = (1.0 + np.sum(max_t2[:, None] >= t2[None, :] - 1e-12, axis=0)) / float(len(max_t2) + 1)

    sig_mask = (p_fdr < float(alpha)).astype(np.float64)
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_vec": diff_vec,
        "diff_mm": diff_mm,
        "signed_mm": signed_mm,
        "vertex_t2": t2,
        "vertex_p_raw": p_raw,
        "vertex_p_fdr": p_fdr,
        "vertex_p_fwer": p_fwer,
        "vertex_sig": sig_mask,
        "n_sig_fdr": int(np.sum(sig_mask > 0.5)),
        "pct_sig_fdr": 100.0 * float(np.mean(sig_mask > 0.5)) if n_v > 0 else 0.0,
        "n_sig_fwer": int(np.sum(p_fwer < float(alpha))) if p_fwer is not None else -1,
    }


# ---------------------------------------------------------------------------
# Centroid Size / Allometry Check
# ---------------------------------------------------------------------------

def _extract_log_centroid_sizes(node, atlas_dir, entries, included_indices, X_all):
    """Extract log(CentroidSize) per included subject from GPA scales or raw meshes."""
    sizes = []
    source = "gpa_scale"
    for k_i, idx in enumerate(included_indices):
        ent = entries[idx]
        rep = ent.get("report", {}) if isinstance(ent.get("report"), dict) else {}
        xf = rep.get("procrustesTransform") if isinstance(rep.get("procrustesTransform"), dict) else None
        sc = float(xf.get("scale", 0.0)) if xf else 0.0
        # If Shape Space GPA scaled raw -> aligned by `sc`, original size is proportional to rms(aligned) / sc
        pts_al = X_all[k_i]
        rms_al = float(np.sqrt(np.mean(np.sum((pts_al - pts_al.mean(axis=0)) ** 2, axis=1))))
        if sc > 1e-12 and abs(sc - 1.0) > 1e-6:
            sizes.append(rms_al / sc)
        else:
            orig = _find_original_subject_mesh(node, atlas_dir, ent["name"], idx)
            if orig is not None and len(orig["points"]) > 0:
                po = orig["points"]
                sizes.append(float(np.sqrt(np.mean(np.sum((po - po.mean(axis=0)) ** 2, axis=1)))))
                source = "raw_mesh_rms"
            else:
                sizes.append(rms_al)
                source = "aligned_rms"
    arr = np.maximum(np.asarray(sizes, dtype=np.float64), 1e-12)
    return np.log(arr), arr, source


# ---------------------------------------------------------------------------
# Main Runner & Report Formatter
# ---------------------------------------------------------------------------

def _resolve_contrast_labels(rows_inc, contrast_factor, level_a_req, level_b_req):
    if contrast_factor == "factor_b":
        c_labels = [r["factor_b"] for r in rows_inc]
    elif contrast_factor == "cell":
        c_labels = [f"{r['factor_a']}:{r['factor_b']}" for r in rows_inc]
    else:
        c_labels = [r["factor_a"] for r in rows_inc]

    levels = sorted(set(c_labels))
    la = level_a_req if (level_a_req and level_a_req in levels) else (levels[0] if len(levels) >= 1 else "")
    lb = level_b_req if (level_b_req and level_b_req in levels and level_b_req != la) else (
        next((lv for lv in levels if lv != la), "")
    )
    return c_labels, levels, la, lb


def compute_group_stats(node):
    """Run complete Group & Factorial Statistical Shape Comparison and cache in hou.session."""
    atlas_dir = _atlas_dir_for_node(node)
    tmpl_path = os.path.join(atlas_dir, "atlas_template.vtk")
    tmpl = _cached_mesh(node, "atlas_template", tmpl_path)
    ssm = _cached_ssm(node, atlas_dir)
    entries = _get_subject_entries(node, atlas_dir)
    if tmpl is None or ssm is None or not entries:
        raise RuntimeError(f"No Atlas & SSM found in {atlas_dir}. Run Atlas & SSM or Load Saved SSM first.")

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

    labels_a = [r["factor_a"] for r in rows_inc]
    labels_b = [r["factor_b"] for r in rows_inc] if is_two_way else None
    if len(set(labels_a)) < 2:
        raise RuntimeError(f"'{fa_name}' needs at least 2 distinct levels (found {sorted(set(labels_a))}).")
    if is_two_way and len(set(labels_b)) < 2:
        raise RuntimeError(f"'{fb_name}' needs at least 2 distinct levels in 2-Way mode (found {sorted(set(labels_b))}).")

    # Detect repeated Subject IDs (handles both 2-way split-plot and 1-way repeated scans)
    sids_raw = [r["subject_id"] for r in rows_inc]
    sids, has_repeated = _normalize_subject_ids(sids_raw, len(rows_inc))

    # Load 3D resampled shapes for included subjects (N_inc, V, 3)
    inc_indices = [r["idx"] for r in rows_inc]
    X_list = []
    for idx in inc_indices:
        m = _cached_mesh(node, f"qa_def_{idx}", entries[idx]["path"])
        if m is None:
            raise RuntimeError(f"Could not read resampled subject mesh: {entries[idx]['path']}")
        X_list.append(m["points"])
    X_all = np.asarray(X_list, dtype=np.float64)  # (N_inc, V, 3)
    n_inc, n_v, _ = X_all.shape

    # Exact full-rank orthonormal projection of centered 3V coordinates -> (N_inc, r)
    # Preserves ALL Euclidean distances & Frobenius sums of squares bit-for-bit identically!
    Y_flat = (X_all - X_all.mean(axis=0, keepdims=True)).reshape(n_inc, 3 * n_v)
    U_y, s_y, _ = np.linalg.svd(Y_flat, full_matrices=False)
    r_eff = int(np.sum(s_y > 1e-12 * max(1.0, float(s_y[0]) if len(s_y) else 1.0)))
    Y_exact = U_y[:, :r_eff] * s_y[None, :r_eff]

    # Retained PC scores from pooled SSM
    k_req = int(node.evalParm("gs_k_modes")) if node.parm("gs_k_modes") else 0
    if k_req <= 0:
        act = int(node.evalParm("ssm_active_modes")) if node.parm("ssm_active_modes") else ssm["nModes"]
        k_use = int(np.clip(act if act > 0 else ssm["nModes"], 1, ssm["nModes"]))
    else:
        k_use = int(np.clip(k_req, 1, ssm["nModes"]))
    Z_k = ssm["pcScores"][inc_indices, :k_use].astype(np.float64)

    n_perms = max(99, int(node.evalParm("gs_n_perms")) if node.parm("gs_n_perms") else 1000)
    alpha = float(node.evalParm("gs_alpha")) if node.parm("gs_alpha") else 0.05
    do_fwer = bool(node.evalParm("gs_vertex_fwer")) if node.parm("gs_vertex_fwer") else False
    seed = int(node.evalParm("gs_seed")) if node.parm("gs_seed") else 42
    rng = np.random.default_rng(None if seed == 0 else seed)

    # Gate 1a: Exact Full-3V RRPP Procrustes ANOVA
    proc_anova = _run_procrustes_anova(
        Y_exact, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng
    )

    # Resolve active contrast factor & Level A vs Level B
    cf = node.parm("gs_contrast_factor").evalAsString() if node.parm("gs_contrast_factor") else "factor_a"
    if not is_two_way:
        cf = "factor_a"
    la_req = node.evalParm("gs_level_a").strip() if node.parm("gs_level_a") else ""
    lb_req = node.evalParm("gs_level_b").strip() if node.parm("gs_level_b") else ""
    c_labels, c_levels, level_a, level_b = _resolve_contrast_labels(rows_inc, cf, la_req, lb_req)
    mask_a = np.array([x == level_a for x in c_labels], dtype=bool)
    mask_b = np.array([x == level_b for x in c_labels], dtype=bool)

    # Gate 1b: Multivariate PC test on active contrast factor (subject-aware permutation)
    mv_test = _multivariate_pc_test(Z_k, c_labels, n_perms, rng, subject_ids=sids)

    # Gate 2: Mode-by-mode univariate tests + FDR (subject-aware permutation)
    mode_rows = _mode_by_mode_tests(
        Z_k, c_labels, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng
    )

    # Gate 3: Cross-Validated Regularized LDA on Level A vs Level B (LOSO-CV when repeated)
    lda_res = _binary_lda_analysis(Z_k, mask_a, mask_b, ssm["modes"], n_perms, rng, subject_ids=sids)

    # Gate 4: Localized Vertex-Wise Surface Testing on Level A vs Level B
    vtx_res = _vertex_wise_contrast(
        X_all, mask_a, mask_b, tmpl["points"], tmpl["faces"], alpha, do_fwer, n_perms, rng, subject_ids=sids
    )

    # Gate 5: Centroid Size / Allometry Check
    log_cs, raw_cs, cs_src = _extract_log_centroid_sizes(node, atlas_dir, entries, inc_indices, X_all)
    cs_anova = _run_procrustes_anova(
        log_cs, labels_a, labels_b, is_two_way, has_repeated, sids, n_perms, rng
    )

    # Per-level mean meshes (for export)
    level_means = {}
    for lv in c_levels:
        mlv = np.array([x == lv for x in c_labels], dtype=bool)
        level_means[lv] = X_all[mlv].mean(axis=0)

    result = {
        "atlas_dir": atlas_dir,
        "design_mode": design_mode,
        "is_two_way": is_two_way,
        "has_repeated": has_repeated,
        "factor_a_name": fa_name,
        "factor_b_name": fb_name,
        "n_included": n_inc,
        "n_total": len(entries),
        "k_modes": k_use,
        "n_perms": n_perms,
        "alpha": alpha,
        "contrast_factor": cf,
        "contrast_levels": c_levels,
        "level_a": level_a,
        "level_b": level_b,
        "n_level_a": int(np.sum(mask_a)),
        "n_level_b": int(np.sum(mask_b)),
        "proc_anova": proc_anova,
        "mv_test": mv_test,
        "mode_rows": mode_rows,
        "lda": lda_res,
        "vertex": vtx_res,
        "centroid_size": {"anova": cs_anova, "source": cs_src, "mean_a": float(raw_cs[mask_a].mean()), "mean_b": float(raw_cs[mask_b].mean())},
        "level_means": level_means,
        "tmpl_points": tmpl["points"],
        "tmpl_faces": _faces_as_tri_array(tmpl["faces"]),
    }
    _set_cached_group_stats(node, result)
    return result


def format_group_stats_report(res):
    """Build concise, publication-style text report for Tab 5 gs_report."""
    fa = res["factor_a_name"]
    fb = res["factor_b_name"]
    lines = []
    if res["is_two_way"]:
        scheme = "Mixed Repeated-Measures (Split-Plot)" if res["has_repeated"] else "Independent 2-Way (Type II RRPP)"
        lines.append(f"Design: 2-Way ({fa} x {fb}) | {scheme} | N={res['n_included']}/{res['n_total']} | K={res['k_modes']} PCs | {res['n_perms']} perms")
    else:
        rep_tag = " | Repeated-Subject Blocked" if res["has_repeated"] else ""
        lines.append(f"Design: 1-Way ({fa}){rep_tag} | N={res['n_included']}/{res['n_total']} | K={res['k_modes']} PCs | {res['n_perms']} perms")

    lines.append("")
    lines.append("1. Omnibus Full-3V Procrustes ANOVA (RRPP):")
    tmap = {"factor_a": fa, "factor_b": fb, "interaction": f"{fa} x {fb}"}
    for k, t in res["proc_anova"]["terms"].items():
        sig = " *" if t["p_perm"] < res["alpha"] else ""
        lines.append(f"   {tmap.get(k, k):18s}: F({t['df_eff']},{t['df_err']}) = {t['F']:.3f}, R^2 = {t['r2']*100:.1f}%, p = {t['p_perm']:.4f}{sig}")

    mv = res["mv_test"]
    mv_sig = " *" if mv["p_perm"] < res["alpha"] else ""
    lines.append(f"   Multivariate PC ({mv['method']}, K={mv['k_modes']}): stat = {mv['stat']:.3f}, p = {mv['p_perm']:.4f}{mv_sig}")

    cs = res["centroid_size"]
    cs_terms = cs["anova"]["terms"]
    cs_str = ", ".join(f"{tmap.get(k, k)} p={v['p_perm']:.4f}" for k, v in cs_terms.items())
    lines.append(f"   Centroid Size (Allometry Check): {cs_str}")

    lines.append("")
    lines.append(f"2. Active Contrast: {res['level_a']} (n={res['n_level_a']}) vs {res['level_b']} (n={res['n_level_b']})")
    lda = res["lda"]
    if lda["valid"]:
        lsig = " *" if lda["p_perm"] < res["alpha"] else ""
        cv_lbl = lda.get("cv_scheme", "LOO-CV")
        pm_lbl = lda.get("perm_scheme", "free")
        lines.append(
            f"   Regularized LDA: {cv_lbl} Acc = {lda['loo_acc']*100:.1f}%, AUC = {lda['loo_auc']:.3f}, "
            f"Mahalanobis D^2 = {lda['mahalanobis_d2']:.2f}, p = {lda['p_perm']:.4f} ({pm_lbl}){lsig}"
        )
    v = res["vertex"]
    v_line = (
        f"   Vertex-Wise Surface: mean diff = {float(np.mean(v['diff_mm'])):.3f} mm "
        f"(max {float(np.max(v['diff_mm'])):.3f} mm) | "
        f"FDR<{res['alpha']}: {v['n_sig_fdr']}/{len(v['diff_mm'])} verts ({v['pct_sig_fdr']:.1f}%)"
    )
    if v["n_sig_fwer"] >= 0:
        v_line += f" | FWER<{res['alpha']}: {v['n_sig_fwer']} verts"
    lines.append(v_line)

    lines.append("")
    lines.append("3. Mode-by-Mode Comparisons:")
    for r in res["mode_rows"]:
        sig = " *" if r["p_fdr"] < res["alpha"] else ""
        base = (
            f"   PC{r['mode']:02d}: {r['test']}={r['stat']:+.3f}, {r['effect_name']}={r['effect']:+.2f}, "
            f"p={r['p_perm']:.4f}, p_FDR={r['p_fdr']:.4f}{sig}"
        )
        if "tw_int_p" in r:
            base += f" | 2-Way p({fa}={r['tw_fa_p']:.3f}, {fb}={r['tw_fb_p']:.3f}, int={r['tw_int_p']:.3f})"
        lines.append(base)
    return "\n".join(lines)


def run_group_stats_button(kwargs):
    """Button callback: run statistical comparison, update gs_report, and recook viewport."""
    node = kwargs["node"]
    try:
        res = compute_group_stats(node)
    except Exception as exc:
        _set_parm_safe(node, "gs_report", f"Error: {exc}")
        _msg(str(exc), hou.severityType.Warning)
        return
    _set_parm_safe(node, "gs_report", format_group_stats_report(res))
    if node.parm("atlas_view") is not None and node.parm("atlas_view").evalAsString() not in ("group_map", "group_morph"):
        _set_parm_safe(node, "atlas_view", "group_map")
    _bump_result_version(node)


def export_group_stats_button(kwargs):
    """Export group_stats_summary.csv, group_modes.csv, group_vertex_stats.vtk, and level mean VTKs."""
    node = kwargs["node"]
    res = get_cached_group_stats(node)
    if res is None:
        try:
            res = compute_group_stats(node)
        except Exception as exc:
            _msg(str(exc), hou.severityType.Warning)
            return

    out_dir = os.path.join(res["atlas_dir"], "group_stats_export")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Summary CSV
    sum_path = os.path.join(out_dir, "group_stats_summary.csv")
    tmap = {"factor_a": res["factor_a_name"], "factor_b": res["factor_b_name"], "interaction": f"{res['factor_a_name']}x{res['factor_b_name']}"}
    with open(sum_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "term_or_metric", "statistic", "df_or_k", "effect_size", "p_value"])
        for k, t in res["proc_anova"]["terms"].items():
            w.writerow(["procrustes_anova_rrpp", tmap.get(k, k), f"{t['F']:.6f}", f"{t['df_eff']},{t['df_err']}", f"R2={t['r2']:.6f}", f"{t['p_perm']:.6f}"])
        mv = res["mv_test"]
        w.writerow(["multivariate_pc", mv["method"], f"{mv['stat']:.6f}", mv["k_modes"], f"perm={mv.get('perm_scheme', 'free')}", f"{mv['p_perm']:.6f}"])
        for k, t in res["centroid_size"]["anova"]["terms"].items():
            w.writerow(["centroid_size_allometry", tmap.get(k, k), f"{t['F']:.6f}", f"{t['df_eff']},{t['df_err']}", f"R2={t['r2']:.6f}", f"{t['p_perm']:.6f}"])
        lda = res["lda"]
        if lda["valid"]:
            cv_lbl = lda.get("cv_scheme", "LOO-CV")
            pm_lbl = lda.get("perm_scheme", "free")
            w.writerow([
                "regularized_lda", f"{res['level_a']}_vs_{res['level_b']}",
                f"D2={lda['mahalanobis_d2']:.6f}", res["k_modes"],
                f"{cv_lbl}_acc={lda['loo_acc']:.4f};AUC={lda['loo_auc']:.4f};perm={pm_lbl}",
                f"{lda['p_perm']:.6f}",
            ])
        v = res["vertex"]
        w.writerow(["vertex_wise", f"{res['level_a']}_vs_{res['level_b']}", f"mean_diff_mm={float(np.mean(v['diff_mm'])):.6f}", len(v["diff_mm"]), f"sig_fdr={v['n_sig_fdr']} ({v['pct_sig_fdr']:.2f}%)", f"alpha={res['alpha']}"])

    # 2. Mode-by-mode CSV
    modes_path = os.path.join(out_dir, "group_modes.csv")
    with open(modes_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        hdr = ["mode", "test", "stat", "effect_name", "effect", "p_perm", "p_fdr", "p_bonf"]
        if res["is_two_way"]:
            hdr += ["tw_factor_a_F", "tw_factor_a_p", "tw_factor_b_F", "tw_factor_b_p", "tw_interaction_F", "tw_interaction_p"]
        w.writerow(hdr)
        for r in res["mode_rows"]:
            row = [r["mode"], r["test"], f"{r['stat']:.6f}", r["effect_name"], f"{r['effect']:.6f}", f"{r['p_perm']:.6f}", f"{r['p_fdr']:.6f}", f"{r['p_bonf']:.6f}"]
            if res["is_two_way"]:
                row += [
                    f"{r.get('tw_fa_F', 0.0):.6f}", f"{r.get('tw_fa_p', 1.0):.6f}",
                    f"{r.get('tw_fb_F', 0.0):.6f}", f"{r.get('tw_fb_p', 1.0):.6f}",
                    f"{r.get('tw_int_F', 0.0):.6f}", f"{r.get('tw_int_p', 1.0):.6f}",
                ]
            w.writerow(row)

    # 3. Vertex-wise annotated VTK on Fréchet mean template
    v = res["vertex"]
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
    vtk_path = os.path.join(out_dir, "group_vertex_stats.vtk")
    write_vtk_polydata(vtk_path, res["tmpl_points"], res["tmpl_faces"], scalars=v_scalars)

    # 4. Per-level mean surface VTKs
    for lv, mpts in res["level_means"].items():
        safe = "".join(c if (c.isalnum() or c in "_-.") else "_" for c in str(lv)) or "level"
        write_vtk_polydata(os.path.join(out_dir, f"mean_{safe}.vtk"), mpts, res["tmpl_faces"])

    _msg(
        f"Exported Group Stats ({res['level_a']} vs {res['level_b']}) to:\n{out_dir}\n\n"
        f"- group_stats_summary.csv\n"
        f"- group_modes.csv\n"
        f"- group_vertex_stats.vtk\n"
        f"- {len(res['level_means'])} per-level mean VTKs"
    )
