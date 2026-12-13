"""Interactive PySide6 PC score / scree / pair-plot viewer & PNG/SVG/CSV exporter.

Adapts the zero-dependency QPainter chart pattern from readPVD::1.0:
- Uses Houdini's built-in PySide6 (QtWidgets / QtGui / QtCore) for the floating
  interactive chart window and high-DPI PNG export.
- Includes pure-Python vector SVG generators (zero QtSvg dependency) and CSV export
  so publication-ready figures can be generated headlessly from any SSM cohort.
"""

import csv
import html
import json
import math
import os
import numpy as np

try:
    import hou
except ImportError:
    hou = None


_PLOT_PALETTE = [
    "#2b8cbe",
    "#f07c2e",
    "#33a02c",
    "#e34a33",
    "#8856a7",
    "#b15928",
    "#e377c2",
    "#17becf",
]

_PC_PLOT_WINDOWS = {}


# ---------------------------------------------------------------------------
# Data Extraction & Geometry Helpers
# ---------------------------------------------------------------------------

def _ellipse_points(xs, ys, n_pts=64, scale=2.44774683068):
    """Compute 95% confidence ellipse (chi2_2 = 5.991 -> sqrt = 2.4477) for 2D points."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if len(x) < 3:
        return []
    mx, my = float(np.mean(x)), float(np.mean(y))
    pts = np.column_stack([x - mx, y - my])
    cov = np.cov(pts, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return []
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)
    radii = scale * np.sqrt(eigvals)
    angles = np.linspace(0.0, 2.0 * math.pi, int(n_pts), endpoint=True)
    circle = np.column_stack([radii[0] * np.cos(angles), radii[1] * np.sin(angles)])
    rot = circle @ eigvecs.T
    return [(mx + float(rot[i, 0]), my + float(rot[i, 1])) for i in range(len(angles))]


def _nice_bounds(vals, pad_frac=0.14):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -1.0, 1.0
    lo, hi = float(np.min(arr)), float(np.max(arr))
    span = hi - lo
    if span < 1e-9:
        half = max(1.0, abs(lo) * 0.25)
        return lo - half, hi + half
    pad = span * float(pad_frac)
    return lo - pad, hi + pad


def _nice_ticks(lo, hi, n_ticks=5):
    if hi <= lo:
        return [lo]
    return [lo + (hi - lo) * i / float(max(1, n_ticks - 1)) for i in range(n_ticks)]


def _read_group_labels_for_plots(node, subject_names):
    """Read optional Factor A / Factor B group labels from the HDA Group Stats table or CSV.

    Matches subjects by exact name, filename stem (without extension), or case-insensitive stem,
    falling back to row order when a table row leaves the subject name blank.
    Returns (groups_a, groups_b, factor_a_name, factor_b_name).
    """
    n = len(subject_names)
    labels_a = [""] * n
    labels_b = [""] * n
    fa_name = "Factor A"
    fb_name = "Factor B"
    if node is None or n == 0:
        return labels_a, labels_b, fa_name, fb_name

    if node.parm("gs_factor_a_name") is not None:
        v = node.evalParm("gs_factor_a_name").strip()
        if v:
            fa_name = v
    if node.parm("gs_factor_b_name") is not None:
        v = node.evalParm("gs_factor_b_name").strip()
        if v:
            fb_name = v

    exact_map = {}
    stem_map = {}
    lower_map = {}
    for i, nm in enumerate(subject_names):
        s = str(nm).strip()
        st = os.path.splitext(s)[0]
        exact_map[s] = i
        stem_map[st] = i
        lower_map[st.lower()] = i

    def _match_idx(raw_name, fallback_idx=None):
        s = str(raw_name or "").strip()
        if s:
            if s in exact_map:
                return exact_map[s]
            st = os.path.splitext(s)[0]
            if st in stem_map:
                return stem_map[st]
            if st.lower() in lower_map:
                return lower_map[st.lower()]
        if fallback_idx is not None and 0 <= fallback_idx < n:
            return fallback_idx
        return -1

    src_p = node.parm("gs_source")
    src = src_p.evalAsString() if src_p is not None else "table"
    if src == "csv":
        csv_p = node.parm("gs_csv_path")
        path = csv_p.evalAsString().strip() if csv_p is not None else ""
        if path:
            path = os.path.abspath(os.path.expanduser(path))
            if os.path.isfile(path):
                rows_loaded = None
                try:
                    loader = globals().get("load_design_rows_from_csv_core")
                    if callable(loader):
                        rows_loaded = loader(path, fa_name, fb_name)
                except Exception:
                    rows_loaded = None
                if rows_loaded is not None:
                    for r_idx, row in enumerate(rows_loaded):
                        idx = _match_idx(row.get("name", ""), r_idx if not row.get("name") else None)
                        if idx >= 0:
                            ga = str(row.get("factor_a", "") or "").strip()
                            gb = str(row.get("factor_b", "") or "").strip()
                            if ga:
                                labels_a[idx] = ga
                            if gb:
                                labels_b[idx] = gb
                else:
                    try:
                        with open(path, "r", encoding="utf-8", newline="") as f:
                            reader = csv.DictReader(f)
                            for r_idx, row in enumerate(reader):
                                sname = (row.get("subject") or row.get("subject_name") or row.get("name") or "").strip()
                                ga = (row.get(fa_name) or row.get("factor_a") or row.get("group") or "").strip()
                                gb = (row.get(fb_name) or row.get("factor_b") or row.get("group_b") or "").strip()
                                idx = _match_idx(sname, r_idx if not sname else None)
                                if idx >= 0:
                                    if ga:
                                        labels_a[idx] = ga
                                    if gb:
                                        labels_b[idx] = gb
                    except Exception:
                        pass
    else:
        num_p = node.parm("gs_num_subjects")
        cnt = int(num_p.eval()) if num_p is not None else 0
        for i in range(1, cnt + 1):
            sp = node.parm(f"gs_subj_name{i}")
            fap = node.parm(f"gs_factor_a{i}")
            fbp = node.parm(f"gs_factor_b{i}")
            if sp is None and fap is None and fbp is None:
                continue
            sname = sp.evalAsString().strip() if sp is not None else ""
            ga = fap.evalAsString().strip() if fap is not None else ""
            gb = fbp.evalAsString().strip() if fbp is not None else ""
            idx = _match_idx(sname, (i - 1) if not sname else None)
            if idx < 0 and (i - 1) < n:
                idx = i - 1
            if idx >= 0:
                if ga:
                    labels_a[idx] = ga
                if gb:
                    labels_b[idx] = gb
    return labels_a, labels_b, fa_name, fb_name


def _resolve_active_groups(data, color_by="group"):
    """Return (per_subject_group_list, legend_title) for the selected color_by mode."""
    n = int(data.get("n_subjects", len(data.get("groups", []))))
    ga = list(data.get("groups", [""] * n))
    gb = list(data.get("groups_b", [""] * n))
    if len(ga) < n:
        ga.extend([""] * (n - len(ga)))
    if len(gb) < n:
        gb.extend([""] * (n - len(gb)))

    if color_by == "none":
        return [""] * n, ""
    if color_by == "group_b":
        return gb, str(data.get("factor_b_name") or "Factor B")
    if color_by == "group_ab":
        comb = []
        for a, b in zip(ga, gb):
            if a and b:
                comb.append(f"{a} / {b}")
            elif a:
                comb.append(a)
            elif b:
                comb.append(b)
            else:
                comb.append("")
        fa_n = str(data.get("factor_a_name") or "Factor A")
        fb_n = str(data.get("factor_b_name") or "Factor B")
        return comb, f"{fa_n} × {fb_n}"
    return ga, str(data.get("factor_a_name") or "Groups")


def gather_pc_plot_data(node):
    """Load SSM PC scores (raw mm and SD-normalized), variance explained, subject names, group labels, and PA noise floor."""
    atlas_dir = _atlas_dir_for_node(node)
    if not atlas_dir or not os.path.isdir(atlas_dir):
        return None
    ssm = _cached_ssm(node, atlas_dir)
    if ssm is None:
        return None

    scores = np.asarray(ssm["pcScores"], dtype=np.float64)
    n_subj, n_modes = scores.shape

    # Prefer real subject names from ssm_modes.bin, then atlas_report/resampled entries, then fallback.
    ssm_names = ssm.get("subjectNames")
    entries = _get_subject_entries(node, atlas_dir)
    if isinstance(ssm_names, (list, tuple)) and len(ssm_names) == n_subj and any(str(s).strip() for s in ssm_names):
        subject_names = [str(s).strip() or f"Subject_{i:02d}" for i, s in enumerate(ssm_names)]
    elif entries and len(entries) == n_subj:
        subject_names = [str(e.get("name", "")).strip() or f"Subject_{i:02d}" for i, e in enumerate(entries)]
    else:
        subject_names = [f"Subject_{i:02d}" for i in range(n_subj)]

    # Standard deviations per PC mode (for -3 SD to +3 SD normalization)
    std_devs = ssm.get("stdDevs")
    if std_devs is None or len(std_devs) != n_modes:
        eigs = ssm.get("eigenvalues")
        if eigs is not None and len(eigs) == n_modes:
            std_devs = np.sqrt(np.maximum(0.0, np.asarray(eigs, dtype=np.float64)))
        else:
            ddof = 1 if n_subj > 1 else 0
            std_devs = np.std(scores, axis=0, ddof=ddof) if n_modes > 0 else np.zeros((0,), dtype=np.float64)
    else:
        std_devs = np.asarray(std_devs, dtype=np.float64)
    safe_sd = np.where(std_devs > 1e-12, std_devs, 1.0)
    scores_sd = np.where(std_devs[None, :] > 1e-12, scores / safe_sd[None, :], 0.0) if n_modes > 0 else np.zeros_like(scores)

    explained = ssm.get("explained")
    if explained is None:
        explained = ssm.get("explainedRatio")
    if explained is None:
        explained = ssm.get("explainedVarianceRatio")
    var_pct = np.asarray(explained if explained is not None else np.zeros(n_modes), dtype=np.float64) * 100.0

    cumulative = ssm.get("cumulative")
    if cumulative is None:
        cumulative = ssm.get("cumulativeRatio")
    if cumulative is None:
        cumulative = ssm.get("cumulativeVarianceRatio")
    cum_pct = np.asarray(cumulative if cumulative is not None else np.cumsum(var_pct / 100.0), dtype=np.float64) * 100.0
    groups, groups_b, factor_a_name, factor_b_name = _read_group_labels_for_plots(node, subject_names)

    # Optional Parallel Analysis noise floor from ssm_session.json
    pa_noise_pct = None
    sess_path = os.path.join(atlas_dir, "ssm_session.json")
    if os.path.isfile(sess_path):
        try:
            with open(sess_path, "r", encoding="utf-8") as sf:
                sdata = json.load(sf)
            pa = sdata.get("parallel_analysis") or sdata.get("mc_noise")
            if isinstance(pa, dict):
                thresh = pa.get("threshold_pct") or pa.get("noise_p95_pct") or pa.get("noise_mean_pct")
                if isinstance(thresh, list) and len(thresh) > 0:
                    pa_noise_pct = [float(x) for x in thresh[:n_modes]]
        except Exception:
            pass

    sel_idx = int(node.evalParm("atlas_subject_idx")) if node.parm("atlas_subject_idx") else -1
    if sel_idx < 0 or sel_idx >= n_subj:
        sel_idx = -1

    # Optional projected subject scores if present in work_dir/project
    proj_scores = None
    proj_scores_sd = None
    proj_name = ""
    try:
        pdir = _mode_output_dir(node, "project")
        pmeta = os.path.join(pdir, ".ims_run_meta.json")
        if os.path.isfile(pmeta):
            with open(pmeta, "r", encoding="utf-8") as mf:
                pm = json.load(mf)
            stem = pm.get("stem", "project_subject")
            pjson = os.path.join(pdir, f"{stem}_projection.json")
            if os.path.isfile(pjson):
                with open(pjson, "r", encoding="utf-8") as jf:
                    pd = json.load(jf)
                sc = pd.get("pcScores") or pd.get("pc_scores") or pd.get("scores")
                if isinstance(sc, list) and len(sc) >= 1:
                    proj_scores = [float(v) for v in sc]
                    proj_scores_sd = [
                        (float(proj_scores[k]) / float(std_devs[k])) if (k < n_modes and std_devs[k] > 1e-12) else 0.0
                        for k in range(len(proj_scores))
                    ]
                    proj_name = stem
    except Exception:
        pass

    return {
        "atlas_dir": atlas_dir,
        "scores": scores,
        "scores_sd": scores_sd,
        "std_devs": std_devs,
        "n_subjects": int(n_subj),
        "n_modes": int(n_modes),
        "subject_names": subject_names,
        "groups": groups,
        "groups_b": groups_b,
        "factor_a_name": factor_a_name,
        "factor_b_name": factor_b_name,
        "var_pct": var_pct,
        "cum_pct": cum_pct,
        "pa_noise_pct": pa_noise_pct,
        "selected_idx": sel_idx,
        "proj_scores": proj_scores,
        "proj_scores_sd": proj_scores_sd,
        "proj_name": proj_name,
    }


def _group_color_map(groups, color_by="group"):
    """Return (ordered_group_names, {group: hex_color}, per_subject_hex_list)."""
    if color_by == "none" or not any(groups):
        return [], {}, [_PLOT_PALETTE[0]] * len(groups)
    uniq = sorted({g for g in groups if g})
    has_unassigned = any(not g for g in groups)
    cmap = {g: _PLOT_PALETTE[i % len(_PLOT_PALETTE)] for i, g in enumerate(uniq)}
    if has_unassigned:
        cmap["Unassigned"] = "#888888"
        uniq.append("Unassigned")
    per_subj = [cmap[g if g else "Unassigned"] for g in groups]
    return uniq, cmap, per_subj


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------

def write_pc_scores_csv(csv_path, data):
    """Write plot-ready PC scores table CSV with subject names, groups, SD-normalized scores, and raw mm scores."""
    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    if "scores_sd" in data and data["scores_sd"] is not None:
        scores_sd = np.asarray(data["scores_sd"], dtype=np.float64)
    else:
        ddof = 1 if n_subj > 1 else 0
        sds = np.std(scores, axis=0, ddof=ddof) if n_modes > 0 else np.zeros((0,), dtype=np.float64)
        scores_sd = np.where(sds[None, :] > 1e-12, scores / np.where(sds > 1e-12, sds, 1.0)[None, :], 0.0)

    groups_a = data.get("groups", [""] * n_subj)
    groups_b = data.get("groups_b", [""] * n_subj)
    has_gb = any(str(g).strip() for g in groups_b)

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        header = ["subject_idx", "subject_name", "group"]
        if has_gb:
            header.append("group_b")
        header += [f"PC{k + 1}_sd" for k in range(n_modes)]
        header += [f"PC{k + 1}_mm_({float(data['var_pct'][k]):.2f}pct)" for k in range(n_modes)]
        w.writerow(header)
        for i in range(n_subj):
            row = [i, data["subject_names"][i], groups_a[i] if i < len(groups_a) else ""]
            if has_gb:
                row.append(groups_b[i] if i < len(groups_b) else "")
            row += [f"{float(scores_sd[i, k]):.6f}" for k in range(n_modes)]
            row += [f"{float(scores[i, k]):.6f}" for k in range(n_modes)]
            w.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# Pure-Python Vector SVG Renderers (Publication-Ready, Zero Dependencies)
# ---------------------------------------------------------------------------

def render_pc_scatter_svg(
    data,
    pc_x=0,
    pc_y=1,
    width=900,
    height=660,
    color_by="group",
    show_labels=True,
    show_ellipses=True,
):
    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    ix = int(np.clip(pc_x, 0, max(0, n_modes - 1)))
    iy = int(np.clip(pc_y, 0, max(0, n_modes - 1)))
    xs = scores[:, ix]
    ys = scores[:, iy]

    x_lo, x_hi = _nice_bounds(xs, 0.16)
    y_lo, y_hi = _nice_bounds(ys, 0.16)
    ml, mr, mt, mb = 84, 175, 56, 72
    pw = max(100, width - ml - mr)
    ph = max(100, height - mt - mb)

    def sx(v):
        return ml + ((float(v) - x_lo) / max(1e-12, x_hi - x_lo)) * pw

    def sy(v):
        return mt + ph - ((float(v) - y_lo) / max(1e-12, y_hi - y_lo)) * ph

    active_groups, _legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;}</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#333333" stroke-width="1.2"/>',
    ]

    # Gridlines & ticks
    for tv in _nice_ticks(x_lo, x_hi, 5):
        px = sx(tv)
        parts.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#e2e2e2" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{mt + ph + 22}" text-anchor="middle" font-size="12" fill="#333">{tv:.2f}</text>')
    for tv in _nice_ticks(y_lo, y_hi, 5):
        py = sy(tv)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e2e2e2" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="12" fill="#333">{tv:.2f}</text>')

    # Zero crosshairs
    if x_lo <= 0.0 <= x_hi:
        zx = sx(0.0)
        parts.append(f'<line x1="{zx:.1f}" y1="{mt}" x2="{zx:.1f}" y2="{mt + ph}" stroke="#888" stroke-width="1" stroke-dasharray="5,4"/>')
    if y_lo <= 0.0 <= y_hi:
        zy = sy(0.0)
        parts.append(f'<line x1="{ml}" y1="{zy:.1f}" x2="{ml + pw}" y2="{zy:.1f}" stroke="#888" stroke-width="1" stroke-dasharray="5,4"/>')

    # 95% confidence ellipses
    if show_ellipses and uniq_g:
        for g in uniq_g:
            idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
            ell = _ellipse_points(xs[idxs], ys[idxs])
            if ell:
                pts_str = " ".join(f"{sx(ex):.1f},{sy(ey):.1f}" for ex, ey in ell)
                col = cmap[g]
                parts.append(f'<polygon points="{pts_str}" fill="{col}" fill-opacity="0.10" stroke="{col}" stroke-width="1.6" stroke-dasharray="6,3"/>')

    # Points & optional labels
    sel_idx = int(data.get("selected_idx", -1))
    for i in range(n_subj):
        px, py = sx(xs[i]), sy(ys[i])
        col = per_col[i]
        if i == sel_idx:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9.5" fill="none" stroke="#111111" stroke-width="2.2"/>')
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        if show_labels:
            lbl = html.escape(str(data["subject_names"][i])[:22])
            parts.append(f'<text x="{px + 8:.1f}" y="{py + 4:.1f}" font-size="10.5" fill="#222222">{lbl}</text>')

    # Optional projected subject
    ps = data.get("proj_scores")
    if ps is not None and len(ps) > max(ix, iy):
        ppx, ppy = sx(ps[ix]), sy(ps[iy])
        parts.append(f'<rect x="{ppx - 6:.1f}" y="{ppy - 6:.1f}" width="12" height="12" transform="rotate(45 {ppx:.1f} {ppy:.1f})" fill="#d62728" stroke="#111" stroke-width="1.4"/>')
        parts.append(f'<text x="{ppx + 10:.1f}" y="{ppy + 4:.1f}" font-size="11" font-weight="bold" fill="#d62728">{html.escape(data.get("proj_name", "Projected"))}</text>')

    # Titles & axis labels
    vx = float(data["var_pct"][ix]) if ix < len(data["var_pct"]) else 0.0
    vy = float(data["var_pct"][iy]) if iy < len(data["var_pct"]) else 0.0
    title = f"PC{ix + 1} vs PC{iy + 1} Scores (N = {n_subj})"
    parts.append(f'<text x="{ml + pw * 0.5:.1f}" y="30" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">{html.escape(title)}</text>')
    parts.append(f'<text x="{ml + pw * 0.5:.1f}" y="{height - 18}" text-anchor="middle" font-size="14" fill="#222">PC{ix + 1} ({vx:.1f}% variance)</text>')
    parts.append(f'<text x="24" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="14" fill="#222" transform="rotate(-90 24 {mt + ph * 0.5:.1f})">PC{iy + 1} ({vy:.1f}% variance)</text>')

    # Legend
    if uniq_g:
        lx = ml + pw + 20
        ly = mt + 14
        parts.append(f'<text x="{lx}" y="{ly}" font-size="13" font-weight="bold" fill="#222">Groups</text>')
        for k, g in enumerate(uniq_g):
            yy = ly + 22 + k * 22
            parts.append(f'<circle cx="{lx + 6}" cy="{yy - 4}" r="5.5" fill="{cmap[g]}"/>')
            parts.append(f'<text x="{lx + 18}" y="{yy}" font-size="12" fill="#222">{html.escape(g[:18])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_scree_svg(data, width=900, height=580):
    var_pct = np.asarray(data["var_pct"], dtype=np.float64)
    cum_pct = np.asarray(data["cum_pct"], dtype=np.float64)
    k_show = min(15, len(var_pct))
    ml, mr, mt, mb = 78, 78, 56, 68
    pw = max(100, width - ml - mr)
    ph = max(100, height - mt - mb)
    ymax_bar = max(10.0, float(np.max(var_pct[:k_show])) * 1.18) if k_show else 100.0

    def sy_bar(v):
        return mt + ph - (float(v) / max(1e-9, ymax_bar)) * ph

    def sy_cum(v):
        return mt + ph - (float(v) / 100.0) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;}</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#333333" stroke-width="1.2"/>',
    ]

    for tv in _nice_ticks(0.0, ymax_bar, 5):
        py = sy_bar(tv)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#e5e5e5" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 10}" y="{py + 4:.1f}" text-anchor="end" font-size="12" fill="#2b8cbe">{tv:.1f}%</text>')

    for tv in (0, 25, 50, 75, 100):
        py = sy_cum(tv)
        parts.append(f'<text x="{ml + pw + 10}" y="{py + 4:.1f}" text-anchor="start" font-size="12" fill="#d95f02">{tv}%</text>')

    step = pw / float(max(1, k_show))
    bar_w = step * 0.56
    cum_pts = []
    for i in range(k_show):
        cx = ml + (i + 0.5) * step
        by = sy_bar(var_pct[i])
        bh = max(0.0, (mt + ph) - by)
        parts.append(f'<rect x="{cx - 0.5 * bar_w:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="#2b8cbe" fill-opacity="0.82"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10.5" fill="#1d5f82">{var_pct[i]:.1f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{mt + ph + 22}" text-anchor="middle" font-size="12" fill="#333">PC{i + 1}</text>')
        cum_pts.append((cx, sy_cum(cum_pct[i])))

    if len(cum_pts) >= 2:
        pts_s = " ".join(f"{x:.1f},{y:.1f}" for x, y in cum_pts)
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="#d95f02" stroke-width="2.4"/>')
    for x, y in cum_pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#d95f02" stroke="#fff" stroke-width="1"/>')

    pa = data.get("pa_noise_pct")
    if pa and len(pa) >= 2:
        pa_pts = [(ml + (i + 0.5) * step, sy_bar(pa[i])) for i in range(min(k_show, len(pa)))]
        pts_s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pa_pts)
        parts.append(f'<polyline points="{pts_s}" fill="none" stroke="#e31a1c" stroke-width="2" stroke-dasharray="6,4"/>')

    parts.append(f'<text x="{ml + pw * 0.5:.1f}" y="30" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">PCA Scree &amp; Cumulative Variance (N = {data["n_subjects"]})</text>')
    parts.append(f'<text x="22" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="13" fill="#2b8cbe" transform="rotate(-90 22 {mt + ph * 0.5:.1f})">Individual Variance (%)</text>')
    parts.append(f'<text x="{width - 18}" y="{mt + ph * 0.5:.1f}" text-anchor="middle" font-size="13" fill="#d95f02" transform="rotate(90 {width - 18} {mt + ph * 0.5:.1f})">Cumulative Variance (%)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_pc_pairplot_svg(data, max_pcs=3, width=920, height=920, color_by="group", show_ellipses=True):
    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    k = max(1, min(int(max_pcs), n_modes))
    ml, mr, mt, mb = 60, 40, 62, 48
    gap = 18
    cell_w = (width - ml - mr - gap * (k - 1)) / float(k)
    cell_h = (height - mt - mb - gap * (k - 1)) / float(k)
    active_groups, _legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)

    bounds = [_nice_bounds(scores[:, m], 0.15) for m in range(k)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;}</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width * 0.5:.1f}" y="32" text-anchor="middle" font-size="17" font-weight="bold" fill="#111">PC1–PC{k} Pair-Plot (N = {n_subj})</text>',
    ]

    for r in range(k):
        for c in range(k):
            x0 = ml + c * (cell_w + gap)
            y0 = mt + r * (cell_h + gap)
            parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="#fafafa" stroke="#444" stroke-width="1"/>')
            if r == c:
                vals = scores[:, r]
                lo, hi = bounds[r]
                bins = min(12, max(5, int(math.sqrt(n_subj) + 2)))
                hist, edges = np.histogram(vals, bins=bins, range=(lo, hi))
                hmax = max(1, int(np.max(hist)))
                for bi in range(bins):
                    bx = x0 + ((edges[bi] - lo) / max(1e-12, hi - lo)) * cell_w
                    bw = ((edges[bi + 1] - edges[bi]) / max(1e-12, hi - lo)) * cell_w
                    bh = (hist[bi] / float(hmax)) * (cell_h * 0.65)
                    parts.append(f'<rect x="{bx + 1:.1f}" y="{y0 + cell_h - bh - 4:.1f}" width="{max(1.0, bw - 2):.1f}" height="{bh:.1f}" fill="#2b8cbe" fill-opacity="0.72"/>')
                vp = float(data["var_pct"][r]) if r < len(data["var_pct"]) else 0.0
                parts.append(f'<text x="{x0 + cell_w * 0.5:.1f}" y="{y0 + 22:.1f}" text-anchor="middle" font-size="13" font-weight="bold" fill="#111">PC{r + 1} ({vp:.1f}%)</text>')
            else:
                xlo, xhi = bounds[c]
                ylo, yhi = bounds[r]
                xs, ys = scores[:, c], scores[:, r]

                def csx(v):
                    return x0 + ((float(v) - xlo) / max(1e-12, xhi - xlo)) * cell_w

                def csy(v):
                    return y0 + cell_h - ((float(v) - ylo) / max(1e-12, yhi - ylo)) * cell_h

                if xlo <= 0.0 <= xhi:
                    parts.append(f'<line x1="{csx(0.0):.1f}" y1="{y0:.1f}" x2="{csx(0.0):.1f}" y2="{y0 + cell_h:.1f}" stroke="#bbb" stroke-width="0.8" stroke-dasharray="4,3"/>')
                if ylo <= 0.0 <= yhi:
                    parts.append(f'<line x1="{x0:.1f}" y1="{csy(0.0):.1f}" x2="{x0 + cell_w:.1f}" y2="{csy(0.0):.1f}" stroke="#bbb" stroke-width="0.8" stroke-dasharray="4,3"/>')
                if show_ellipses and uniq_g:
                    for g in uniq_g:
                        idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
                        ell = _ellipse_points(xs[idxs], ys[idxs], n_pts=48)
                        if ell:
                            pts_str = " ".join(f"{csx(ex):.1f},{csy(ey):.1f}" for ex, ey in ell)
                            parts.append(f'<polygon points="{pts_str}" fill="{cmap[g]}" fill-opacity="0.09" stroke="{cmap[g]}" stroke-width="1.2"/>')
                for i in range(n_subj):
                    parts.append(f'<circle cx="{csx(xs[i]):.1f}" cy="{csy(ys[i]):.1f}" r="4.0" fill="{per_col[i]}" stroke="#fff" stroke-width="0.8"/>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# PySide6 QPainter Renderers (Floating Interactive Window + Headless PNG)
# ---------------------------------------------------------------------------

def _import_pyside():
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        return QtCore, QtGui, QtWidgets
    except Exception:
        return None, None, None


def draw_pc_scatter(
    painter,
    rect,
    data,
    pc_x=0,
    pc_y=1,
    color_by="group",
    show_labels=True,
    show_ellipses=True,
    hover_idx=-1,
    theme="dark",
):
    """Draw PCx vs PCy scatter plot onto a QPainter; returns [(sx, sy, subj_idx), ...]."""
    QtCore, QtGui, _ = _import_pyside()
    if QtGui is None:
        return []

    dark = (theme == "dark")
    bg_col = QtGui.QColor("#1e2024" if dark else "#ffffff")
    plot_bg = QtGui.QColor("#262930" if dark else "#fafafa")
    fg_col = QtGui.QColor("#e8ecf0" if dark else "#222222")
    grid_col = QtGui.QColor("#383d47" if dark else "#e2e2e2")
    axis_col = QtGui.QColor("#808894" if dark else "#444444")

    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.fillRect(rect, bg_col)

    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    if n_subj == 0 or n_modes == 0:
        painter.setPen(fg_col)
        painter.drawText(rect, QtCore.Qt.AlignCenter, "No PCA scores available.")
        painter.restore()
        return []

    ix = int(np.clip(pc_x, 0, n_modes - 1))
    iy = int(np.clip(pc_y, 0, n_modes - 1))
    xs = scores[:, ix]
    ys = scores[:, iy]
    x_lo, x_hi = _nice_bounds(xs, 0.16)
    y_lo, y_hi = _nice_bounds(ys, 0.16)

    active_groups, _legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)
    ml, mt, mb = 78, 46, 58
    mr = 155 if uniq_g else 32
    pw = max(60, rect.width() - ml - mr)
    ph = max(60, rect.height() - mt - mb)
    x0 = rect.left() + ml
    y0 = rect.top() + mt

    def sx(v):
        return x0 + ((float(v) - x_lo) / max(1e-12, x_hi - x_lo)) * pw

    def sy(v):
        return y0 + ph - ((float(v) - y_lo) / max(1e-12, y_hi - y_lo)) * ph

    painter.fillRect(QtCore.QRectF(x0, y0, pw, ph), plot_bg)

    # Grid & ticks
    small_font = QtGui.QFont()
    small_font.setPointSize(9)
    painter.setFont(small_font)
    for tv in _nice_ticks(x_lo, x_hi, 5):
        px = sx(tv)
        painter.setPen(QtGui.QPen(grid_col, 1))
        painter.drawLine(QtCore.QPointF(px, y0), QtCore.QPointF(px, y0 + ph))
        painter.setPen(fg_col)
        painter.drawText(QtCore.QRectF(px - 36, y0 + ph + 4, 72, 18), QtCore.Qt.AlignCenter, f"{tv:.2f}")
    for tv in _nice_ticks(y_lo, y_hi, 5):
        py = sy(tv)
        painter.setPen(QtGui.QPen(grid_col, 1))
        painter.drawLine(QtCore.QPointF(x0, py), QtCore.QPointF(x0 + pw, py))
        painter.setPen(fg_col)
        painter.drawText(QtCore.QRectF(x0 - 70, py - 9, 64, 18), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{tv:.2f}")

    # Zero crosshairs
    dash_pen = QtGui.QPen(axis_col, 1, QtCore.Qt.DashLine)
    painter.setPen(dash_pen)
    if x_lo <= 0.0 <= x_hi:
        zx = sx(0.0)
        painter.drawLine(QtCore.QPointF(zx, y0), QtCore.QPointF(zx, y0 + ph))
    if y_lo <= 0.0 <= y_hi:
        zy = sy(0.0)
        painter.drawLine(QtCore.QPointF(x0, zy), QtCore.QPointF(x0 + pw, zy))

    # Plot frame
    painter.setPen(QtGui.QPen(axis_col, 1.2))
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawRect(QtCore.QRectF(x0, y0, pw, ph))

    # 95% confidence ellipses
    if show_ellipses and uniq_g:
        for g in uniq_g:
            idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
            ell = _ellipse_points(xs[idxs], ys[idxs])
            if ell:
                poly = QtGui.QPolygonF([QtCore.QPointF(sx(ex), sy(ey)) for ex, ey in ell])
                qc = QtGui.QColor(cmap[g])
                fill_c = QtGui.QColor(qc.red(), qc.green(), qc.blue(), 28)
                painter.setBrush(QtGui.QBrush(fill_c))
                painter.setPen(QtGui.QPen(qc, 1.6, QtCore.Qt.DashLine))
                painter.drawPolygon(poly)

    # Points
    sel_idx = int(data.get("selected_idx", -1))
    screen_pts = []
    for i in range(n_subj):
        px, py = sx(xs[i]), sy(ys[i])
        screen_pts.append((px, py, i))
        qc = QtGui.QColor(per_col[i])
        if i == sel_idx or i == hover_idx:
            ring_col = QtGui.QColor("#ffd43b" if i == hover_idx else ("#ffffff" if dark else "#111111"))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.setPen(QtGui.QPen(ring_col, 2.4))
            painter.drawEllipse(QtCore.QPointF(px, py), 9.0, 9.0)
        painter.setBrush(QtGui.QBrush(qc))
        painter.setPen(QtGui.QPen(QtGui.QColor("#111" if dark else "#fff"), 1.1))
        painter.drawEllipse(QtCore.QPointF(px, py), 5.5, 5.5)
        if show_labels:
            painter.setPen(fg_col)
            painter.drawText(QtCore.QPointF(px + 8, py + 4), str(data["subject_names"][i])[:22])

    # Projected subject diamond
    ps = data.get("proj_scores")
    if ps is not None and len(ps) > max(ix, iy):
        ppx, ppy = sx(ps[ix]), sy(ps[iy])
        diamond = QtGui.QPolygonF([
            QtCore.QPointF(ppx, ppy - 7),
            QtCore.QPointF(ppx + 7, ppy),
            QtCore.QPointF(ppx, ppy + 7),
            QtCore.QPointF(ppx - 7, ppy),
        ])
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#e34a33")))
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.3))
        painter.drawPolygon(diamond)
        painter.setPen(QtGui.QColor("#ff8a75" if dark else "#b32412"))
        painter.drawText(QtCore.QPointF(ppx + 10, ppy + 4), data.get("proj_name", "Projected"))

    # Titles & axis labels
    title_font = QtGui.QFont()
    title_font.setPointSize(12)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(fg_col)
    painter.drawText(QtCore.QRectF(x0, rect.top() + 8, pw, 28), QtCore.Qt.AlignCenter, f"PC{ix + 1} vs PC{iy + 1} Scores (N = {n_subj})")

    ax_font = QtGui.QFont()
    ax_font.setPointSize(10)
    painter.setFont(ax_font)
    vx = float(data["var_pct"][ix]) if ix < len(data["var_pct"]) else 0.0
    vy = float(data["var_pct"][iy]) if iy < len(data["var_pct"]) else 0.0
    painter.drawText(QtCore.QRectF(x0, y0 + ph + 26, pw, 24), QtCore.Qt.AlignCenter, f"PC{ix + 1} ({vx:.1f}% variance)")

    painter.save()
    painter.translate(rect.left() + 18, y0 + ph * 0.5)
    painter.rotate(-90.0)
    painter.drawText(QtCore.QRectF(-120, -10, 240, 20), QtCore.Qt.AlignCenter, f"PC{iy + 1} ({vy:.1f}% variance)")
    painter.restore()

    # Legend
    if uniq_g:
        lx = x0 + pw + 18
        ly = y0 + 10
        painter.setFont(ax_font)
        painter.setPen(fg_col)
        painter.drawText(QtCore.QPointF(lx, ly + 8), "Groups")
        painter.setFont(small_font)
        for k, g in enumerate(uniq_g):
            yy = ly + 28 + k * 22
            painter.setBrush(QtGui.QBrush(QtGui.QColor(cmap[g])))
            painter.setPen(QtCore.Qt.NoPen)
            painter.drawEllipse(QtCore.QPointF(lx + 6, yy - 4), 5.0, 5.0)
            painter.setPen(fg_col)
            painter.drawText(QtCore.QPointF(lx + 16, yy), g[:18])

    painter.restore()
    return screen_pts


def draw_scree_plot(painter, rect, data, theme="dark"):
    """Draw Scree & Cumulative Variance plot onto a QPainter."""
    QtCore, QtGui, _ = _import_pyside()
    if QtGui is None:
        return

    dark = (theme == "dark")
    bg_col = QtGui.QColor("#1e2024" if dark else "#ffffff")
    plot_bg = QtGui.QColor("#262930" if dark else "#fafafa")
    fg_col = QtGui.QColor("#e8ecf0" if dark else "#222222")
    grid_col = QtGui.QColor("#383d47" if dark else "#e2e2e2")

    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.fillRect(rect, bg_col)

    var_pct = np.asarray(data["var_pct"], dtype=np.float64)
    cum_pct = np.asarray(data["cum_pct"], dtype=np.float64)
    k_show = min(15, len(var_pct))
    if k_show == 0:
        painter.setPen(fg_col)
        painter.drawText(rect, QtCore.Qt.AlignCenter, "No variance data available.")
        painter.restore()
        return

    ml, mr, mt, mb = 70, 70, 46, 54
    pw = max(60, rect.width() - ml - mr)
    ph = max(60, rect.height() - mt - mb)
    x0 = rect.left() + ml
    y0 = rect.top() + mt
    ymax_bar = max(10.0, float(np.max(var_pct[:k_show])) * 1.18)

    def sy_bar(v):
        return y0 + ph - (float(v) / max(1e-9, ymax_bar)) * ph

    def sy_cum(v):
        return y0 + ph - (float(v) / 100.0) * ph

    painter.fillRect(QtCore.QRectF(x0, y0, pw, ph), plot_bg)

    small_font = QtGui.QFont()
    small_font.setPointSize(9)
    painter.setFont(small_font)
    for tv in _nice_ticks(0.0, ymax_bar, 5):
        py = sy_bar(tv)
        painter.setPen(QtGui.QPen(grid_col, 1))
        painter.drawLine(QtCore.QPointF(x0, py), QtCore.QPointF(x0 + pw, py))
        painter.setPen(QtGui.QColor("#5bb4e5" if dark else "#2b8cbe"))
        painter.drawText(QtCore.QRectF(x0 - 64, py - 9, 58, 18), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"{tv:.1f}%")

    for tv in (0, 25, 50, 75, 100):
        py = sy_cum(tv)
        painter.setPen(QtGui.QColor("#f59b42" if dark else "#d95f02"))
        painter.drawText(QtCore.QRectF(x0 + pw + 6, py - 9, 54, 18), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, f"{tv}%")

    step = pw / float(k_show)
    bar_w = step * 0.56
    cum_pts = []
    for i in range(k_show):
        cx = x0 + (i + 0.5) * step
        by = sy_bar(var_pct[i])
        bh = max(0.0, (y0 + ph) - by)
        painter.setBrush(QtGui.QBrush(QtGui.QColor(43, 140, 190, 210)))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRect(QtCore.QRectF(cx - 0.5 * bar_w, by, bar_w, bh))
        painter.setPen(fg_col)
        painter.drawText(QtCore.QRectF(cx - 24, by - 18, 48, 16), QtCore.Qt.AlignCenter, f"{var_pct[i]:.1f}%")
        painter.drawText(QtCore.QRectF(cx - 22, y0 + ph + 4, 44, 18), QtCore.Qt.AlignCenter, f"PC{i + 1}")
        cum_pts.append(QtCore.QPointF(cx, sy_cum(cum_pct[i])))

    if len(cum_pts) >= 2:
        painter.setPen(QtGui.QPen(QtGui.QColor("#f07c2e"), 2.4))
        painter.drawPolyline(QtGui.QPolygonF(cum_pts))
    for pt in cum_pts:
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#f07c2e")))
        painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1))
        painter.drawEllipse(pt, 4.0, 4.0)

    pa = data.get("pa_noise_pct")
    if pa and len(pa) >= 2:
        pa_pts = [QtCore.QPointF(x0 + (i + 0.5) * step, sy_bar(pa[i])) for i in range(min(k_show, len(pa)))]
        painter.setPen(QtGui.QPen(QtGui.QColor("#e34a33"), 2.0, QtCore.Qt.DashLine))
        painter.drawPolyline(QtGui.QPolygonF(pa_pts))

    painter.setPen(QtGui.QPen(QtGui.QColor("#808894" if dark else "#444444"), 1.2))
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawRect(QtCore.QRectF(x0, y0, pw, ph))

    title_font = QtGui.QFont()
    title_font.setPointSize(12)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(fg_col)
    painter.drawText(QtCore.QRectF(x0, rect.top() + 8, pw, 28), QtCore.Qt.AlignCenter, f"Scree & Cumulative Variance (N = {data['n_subjects']})")
    painter.restore()


def draw_pc_pairplot(painter, rect, data, max_pcs=3, color_by="group", show_ellipses=True, theme="dark"):
    """Draw a KxK PC pair-plot matrix onto a QPainter."""
    QtCore, QtGui, _ = _import_pyside()
    if QtGui is None:
        return

    dark = (theme == "dark")
    bg_col = QtGui.QColor("#1e2024" if dark else "#ffffff")
    cell_bg = QtGui.QColor("#262930" if dark else "#fafafa")
    fg_col = QtGui.QColor("#e8ecf0" if dark else "#222222")
    frame_col = QtGui.QColor("#707884" if dark else "#444444")

    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.fillRect(rect, bg_col)

    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    k = max(1, min(int(max_pcs), n_modes))
    active_groups, _legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)

    ml, mr, mt, mb = 36, 36, 46, 28
    gap = 12
    cw = max(30.0, (rect.width() - ml - mr - gap * (k - 1)) / float(k))
    ch = max(30.0, (rect.height() - mt - mb - gap * (k - 1)) / float(k))
    bounds = [_nice_bounds(scores[:, m], 0.15) for m in range(k)]

    title_font = QtGui.QFont()
    title_font.setPointSize(12)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(fg_col)
    painter.drawText(QtCore.QRectF(rect.left(), rect.top() + 8, rect.width(), 28), QtCore.Qt.AlignCenter, f"PC1–PC{k} Pair-Plot (N = {n_subj})")

    lbl_font = QtGui.QFont()
    lbl_font.setPointSize(10)
    lbl_font.setBold(True)

    for r in range(k):
        for c in range(k):
            x0 = rect.left() + ml + c * (cw + gap)
            y0 = rect.top() + mt + r * (ch + gap)
            painter.fillRect(QtCore.QRectF(x0, y0, cw, ch), cell_bg)
            if r == c:
                vals = scores[:, r]
                lo, hi = bounds[r]
                bins = min(12, max(5, int(math.sqrt(n_subj) + 2)))
                hist, edges = np.histogram(vals, bins=bins, range=(lo, hi))
                hmax = max(1, int(np.max(hist)))
                painter.setBrush(QtGui.QBrush(QtGui.QColor(43, 140, 190, 190)))
                painter.setPen(QtCore.Qt.NoPen)
                for bi in range(bins):
                    bx = x0 + ((edges[bi] - lo) / max(1e-12, hi - lo)) * cw
                    bw = ((edges[bi + 1] - edges[bi]) / max(1e-12, hi - lo)) * cw
                    bh = (hist[bi] / float(hmax)) * (ch * 0.62)
                    painter.drawRect(QtCore.QRectF(bx + 1, y0 + ch - bh - 3, max(1.0, bw - 2), bh))
                vp = float(data["var_pct"][r]) if r < len(data["var_pct"]) else 0.0
                painter.setFont(lbl_font)
                painter.setPen(fg_col)
                painter.drawText(QtCore.QRectF(x0, y0 + 6, cw, 22), QtCore.Qt.AlignCenter, f"PC{r + 1} ({vp:.1f}%)")
            else:
                xlo, xhi = bounds[c]
                ylo, yhi = bounds[r]
                xs, ys = scores[:, c], scores[:, r]

                def csx(v):
                    return x0 + ((float(v) - xlo) / max(1e-12, xhi - xlo)) * cw

                def csy(v):
                    return y0 + ch - ((float(v) - ylo) / max(1e-12, yhi - ylo)) * ch

                if show_ellipses and uniq_g:
                    for g in uniq_g:
                        idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
                        ell = _ellipse_points(xs[idxs], ys[idxs], n_pts=48)
                        if ell:
                            poly = QtGui.QPolygonF([QtCore.QPointF(csx(ex), csy(ey)) for ex, ey in ell])
                            qc = QtGui.QColor(cmap[g])
                            painter.setBrush(QtGui.QBrush(QtGui.QColor(qc.red(), qc.green(), qc.blue(), 24)))
                            painter.setPen(QtGui.QPen(qc, 1.2))
                            painter.drawPolygon(poly)
                for i in range(n_subj):
                    painter.setBrush(QtGui.QBrush(QtGui.QColor(per_col[i])))
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.drawEllipse(QtCore.QPointF(csx(xs[i]), csy(ys[i])), 3.8, 3.8)

            painter.setPen(QtGui.QPen(frame_col, 1.0))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(QtCore.QRectF(x0, y0, cw, ch))

    painter.restore()


def _save_png_via_qimage(path, width, height, draw_fn):
    """Render via headless QImage + QPainter if PySide6 is available; returns True on success."""
    QtCore, QtGui, _ = _import_pyside()
    if QtGui is None:
        return False
    try:
        img = QtGui.QImage(int(width), int(height), QtGui.QImage.Format_ARGB32)
        img.fill(QtGui.QColor("#ffffff"))
        painter = QtGui.QPainter(img)
        draw_fn(painter, QtCore.QRect(0, 0, int(width), int(height)))
        painter.end()
        return bool(img.save(path, "PNG"))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1D PC Score Line Plot (-3 SD to +3 SD, 0 = Mean Shape)
# ---------------------------------------------------------------------------

def _sd_line_scores_and_bounds(data, max_pcs=6):
    """Return (scores_sd (N, K), k_modes, sd_limit) with symmetric limit >= 3.0."""
    scores = np.asarray(data["scores"], dtype=np.float64)
    n_subj, n_modes = scores.shape
    if "scores_sd" in data and data["scores_sd"] is not None:
        scores_sd = np.asarray(data["scores_sd"], dtype=np.float64)
    else:
        ddof = 1 if n_subj > 1 else 0
        sds = np.std(scores, axis=0, ddof=ddof) if n_modes > 0 else np.zeros((0,), dtype=np.float64)
        scores_sd = np.where(sds[None, :] > 1e-12, scores / np.where(sds > 1e-12, sds, 1.0)[None, :], 0.0)
    k = max(1, min(int(max_pcs), n_modes)) if n_modes > 0 else 0
    sd_lim = 3.0
    if k > 0 and n_subj > 0:
        finite = scores_sd[:, :k]
        finite = finite[np.isfinite(finite)]
        if finite.size > 0:
            max_abs = float(np.max(np.abs(finite)))
            if max_abs > 3.15:
                sd_lim = float(math.ceil(max_abs))
    proj_sd = data.get("proj_scores_sd")
    if proj_sd and k > 0:
        pvals = [abs(float(proj_sd[m])) for m in range(min(k, len(proj_sd))) if math.isfinite(float(proj_sd[m]))]
        if pvals and max(pvals) > sd_lim + 0.15:
            sd_lim = float(math.ceil(max(pvals)))
    return scores_sd, k, sd_lim


def _sd_line_y_offsets(xs_sd, active_groups, uniq_g, lane_half_h):
    """Compute per-subject vertical offsets within a PC row so group clusters & close dots don't collide."""
    n = len(xs_sd)
    offsets = [0.0] * n
    if n == 0:
        return offsets

    # If groups are active, separate groups into gentle horizontal sub-lanes within the row
    group_lane = {}
    n_g = len(uniq_g)
    if n_g > 1:
        spread = min(lane_half_h * 0.58, 14.0)
        for gi, g in enumerate(uniq_g):
            frac = (gi / float(n_g - 1)) * 2.0 - 1.0  # [-1, +1]
            group_lane[g] = frac * spread
    else:
        for g in uniq_g:
            group_lane[g] = 0.0

    # Within each lane, apply deterministic beeswarm staggering when two dots are within 0.14 SD
    order = sorted(range(n), key=lambda i: float(xs_sd[i]))
    placed = []  # (x, y)
    step = min(lane_half_h * 0.24, 6.5)
    for idx in order:
        x = float(xs_sd[idx])
        gkey = (active_groups[idx] or "Unassigned") if uniq_g else ""
        base_y = group_lane.get(gkey, 0.0)
        y = base_y
        # Try candidate offsets 0, +1, -1, +2, -2, ...
        for ring in range(0, 7):
            cands = [base_y] if ring == 0 else [base_y + ring * step, base_y - ring * step]
            found = False
            for cy in cands:
                if abs(cy) > lane_half_h * 0.88:
                    continue
                if all(abs(x - px) > 0.14 or abs(cy - py) > step * 0.85 for px, py in placed):
                    y = cy
                    found = True
                    break
            if found:
                break
        offsets[idx] = y
        placed.append((x, y))
    return offsets


def render_pc_sd_line_svg(
    data,
    max_pcs=6,
    width=960,
    height=None,
    color_by="group",
    show_labels=True,
):
    """Render publication-ready SVG of per-PC -3 SD to +3 SD score lines (0 = mean shape)."""
    scores_sd, k, sd_lim = _sd_line_scores_and_bounds(data, max_pcs=max_pcs)
    n_subj = int(data["n_subjects"])
    if k == 0 or n_subj == 0:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="200"><text x="300" y="100" text-anchor="middle">No PCA scores available.</text></svg>'

    active_groups, legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)

    row_h = 88 if (n_subj <= 18 and show_labels) else 76
    mt, mb = 60, 74
    if height is None:
        height = max(320, mt + mb + k * row_h)
    ml = 132
    mr = 185 if (uniq_g or data.get("proj_scores_sd")) else 42
    pw = max(200, width - ml - mr)
    ph = max(120, height - mt - mb)
    eff_row_h = ph / float(k)
    lane_half = min(24.0, eff_row_h * 0.34)

    def sx(z):
        return ml + ((float(z) + sd_lim) / (2.0 * sd_lim)) * pw

    ticks = list(range(-int(sd_lim), int(sd_lim) + 1))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;}</style>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#333333" stroke-width="1.2"/>',
        f'<text x="{ml + pw * 0.5:.1f}" y="30" text-anchor="middle" font-size="16" font-weight="bold" fill="#111111">PC Score Distribution (−{int(sd_lim)} SD to +{int(sd_lim)} SD, N = {n_subj})</text>',
        f'<text x="{ml + pw * 0.5:.1f}" y="47" text-anchor="middle" font-size="11" fill="#666666">0 = Mean Shape · Each dot is a subject</text>',
    ]

    # Vertical SD gridlines & bottom ticks
    for tv in ticks:
        tx = sx(tv)
        is_zero = (tv == 0)
        col = "#444444" if is_zero else "#e0e0e0"
        sw = "1.6" if is_zero else "1.0"
        dash = ' stroke-dasharray="6,4"' if is_zero else ""
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lbl = "0 (Mean)" if is_zero else f"{tv:+d} SD"
        fw = "bold" if is_zero else "normal"
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 20}" text-anchor="middle" font-size="11" font-weight="{fw}" fill="#333333">{lbl}</text>')

    parts.append(f'<text x="{ml + pw * 0.5:.1f}" y="{height - 16}" text-anchor="middle" font-size="13" font-weight="bold" fill="#111111">Standard Deviations from Mean Shape (SD)</text>')

    # Per-PC horizontal lines, group mean/SD bars, and subject markers
    sel_idx = int(data.get("selected_idx", -1))
    proj_sd = data.get("proj_scores_sd")
    for m in range(k):
        cy = mt + (m + 0.5) * eff_row_h
        # Horizontal PC number line
        parts.append(f'<line x1="{ml}" y1="{cy:.1f}" x2="{ml + pw}" y2="{cy:.1f}" stroke="#888888" stroke-width="1.4"/>')
        # Row separator
        if m > 0:
            sy_sep = mt + m * eff_row_h
            parts.append(f'<line x1="{ml}" y1="{sy_sep:.1f}" x2="{ml + pw}" y2="{sy_sep:.1f}" stroke="#ececec" stroke-width="1.0"/>')
        # Left PC label + variance %
        vp = float(data["var_pct"][m]) if m < len(data["var_pct"]) else 0.0
        parts.append(f'<text x="{ml - 12}" y="{cy - 2:.1f}" text-anchor="end" font-size="13" font-weight="bold" fill="#111111">PC{m + 1}</text>')
        parts.append(f'<text x="{ml - 12}" y="{cy + 13:.1f}" text-anchor="end" font-size="10.5" fill="#666666">({vp:.1f}%)</text>')

        vals = scores_sd[:, m]
        y_offs = _sd_line_y_offsets(vals, active_groups, uniq_g, lane_half)

        # Group mean vertical ticks & +/-1 SD whiskers when groups are present
        if uniq_g:
            n_g = len(uniq_g)
            spread = min(lane_half * 0.58, 14.0) if n_g > 1 else 0.0
            for gi, g in enumerate(uniq_g):
                idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
                if not idxs:
                    continue
                gvals = vals[idxs]
                gmean = float(np.mean(gvals))
                gsd = float(np.std(gvals, ddof=1)) if len(idxs) >= 2 else 0.0
                gy = cy + (((gi / float(n_g - 1)) * 2.0 - 1.0) * spread if n_g > 1 else 0.0)
                gc = cmap[g]
                if gsd > 1e-6:
                    x1 = sx(max(-sd_lim, gmean - gsd))
                    x2 = sx(min(sd_lim, gmean + gsd))
                    parts.append(f'<line x1="{x1:.1f}" y1="{gy:.1f}" x2="{x2:.1f}" y2="{gy:.1f}" stroke="{gc}" stroke-width="2.4" stroke-opacity="0.45"/>')
                mx = sx(gmean)
                parts.append(f'<line x1="{mx:.1f}" y1="{gy - 7:.1f}" x2="{mx:.1f}" y2="{gy + 7:.1f}" stroke="{gc}" stroke-width="2.4"/>')

        # Subject dots
        for i in range(n_subj):
            px = sx(vals[i])
            py = cy + y_offs[i]
            r = 6.5 if i == sel_idx else 5.2
            stroke = "#111111" if i == sel_idx else "#ffffff"
            sw = "2.2" if i == sel_idx else "1.1"
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{per_col[i]}" stroke="{stroke}" stroke-width="{sw}"/>')
            if show_labels and n_subj <= 24:
                lbl_dy = -9.0 if (i % 2 == 0) else 15.0
                nm = html.escape(str(data["subject_names"][i])[:18])
                parts.append(f'<text x="{px:.1f}" y="{py + lbl_dy:.1f}" text-anchor="middle" font-size="9.5" fill="#333333">{nm}</text>')

        # Projected subject diamond if present
        if proj_sd and m < len(proj_sd):
            px = sx(proj_sd[m])
            pts = f"{px:.1f},{cy - 7:.1f} {px + 7:.1f},{cy:.1f} {px:.1f},{cy + 7:.1f} {px - 7:.1f},{cy:.1f}"
            parts.append(f'<polygon points="{pts}" fill="#ffd700" stroke="#111111" stroke-width="1.4"/>')

    # Legend
    lx = ml + pw + 18
    ly = mt + 16
    if uniq_g:
        ltitle = html.escape(legend_title or "Groups")
        parts.append(f'<text x="{lx}" y="{ly}" font-size="12.5" font-weight="bold" fill="#222222">{ltitle}</text>')
        ly += 20
        for g in uniq_g:
            parts.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="5" fill="{cmap[g]}" stroke="#ffffff" stroke-width="1"/>')
            parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="11.5" fill="#222222">{html.escape(str(g)[:20])}</text>')
            ly += 19
        ly += 8
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 14}" y2="{ly - 4}" stroke="#666" stroke-width="2.4" stroke-opacity="0.5"/>')
        parts.append(f'<line x1="{lx + 7}" y1="{ly - 10}" x2="{lx + 7}" y2="{ly + 2}" stroke="#444" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx + 20}" y="{ly}" font-size="10.5" fill="#555555">Group Mean ±1 SD</text>')
        ly += 20
    if proj_sd:
        pts = f"{lx + 6},{ly - 10} {lx + 12},{ly - 4} {lx + 6},{ly + 2} {lx},{ly - 4}"
        parts.append(f'<polygon points="{pts}" fill="#ffd700" stroke="#111111" stroke-width="1.2"/>')
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="11" fill="#222222">{html.escape((data.get("proj_name") or "Projected")[:18])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def draw_pc_sd_line(
    painter,
    rect,
    data,
    max_pcs=6,
    color_by="group",
    show_labels=True,
    hover_idx=-1,
    theme="dark",
):
    """Draw per-PC -3 SD to +3 SD horizontal score line plot onto QPainter; returns [(sx, sy, subj_idx), ...]."""
    QtCore, QtGui, _ = _import_pyside()
    if QtGui is None:
        return []

    dark = (theme == "dark")
    bg_col = QtGui.QColor("#1e2024" if dark else "#ffffff")
    plot_bg = QtGui.QColor("#262930" if dark else "#fafafa")
    fg_col = QtGui.QColor("#e8ecf0" if dark else "#222222")
    muted_col = QtGui.QColor("#9aa3b0" if dark else "#666666")
    grid_col = QtGui.QColor("#383d47" if dark else "#e2e2e2")
    zero_col = QtGui.QColor("#c6cdd8" if dark else "#444444")
    line_col = QtGui.QColor("#69717e" if dark else "#888888")

    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.fillRect(rect, bg_col)

    scores_sd, k, sd_lim = _sd_line_scores_and_bounds(data, max_pcs=max_pcs)
    n_subj = int(data["n_subjects"])
    if k == 0 or n_subj == 0:
        painter.setPen(fg_col)
        painter.drawText(rect, QtCore.Qt.AlignCenter, "No PCA scores available.")
        painter.restore()
        return []

    active_groups, legend_title = _resolve_active_groups(data, color_by)
    uniq_g, cmap, per_col = _group_color_map(active_groups, color_by)

    ml, mt, mb = 116, 54, 62
    mr = 170 if (uniq_g or data.get("proj_scores_sd")) else 36
    pw = max(120, rect.width() - ml - mr)
    ph = max(100, rect.height() - mt - mb)
    x0 = rect.left() + ml
    y0 = rect.top() + mt
    eff_row_h = ph / float(k)
    lane_half = min(24.0, eff_row_h * 0.34)

    def sx(z):
        return x0 + ((float(z) + sd_lim) / (2.0 * sd_lim)) * pw

    painter.fillRect(QtCore.QRectF(x0, y0, pw, ph), plot_bg)

    # Title & subtitle
    title_font = QtGui.QFont()
    title_font.setPointSize(12)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(fg_col)
    painter.drawText(
        QtCore.QRectF(x0, rect.top() + 6, pw, 22),
        QtCore.Qt.AlignCenter,
        f"PC Score Distribution (−{int(sd_lim)} SD to +{int(sd_lim)} SD, N = {n_subj})",
    )
    sub_font = QtGui.QFont()
    sub_font.setPointSize(9)
    painter.setFont(sub_font)
    painter.setPen(muted_col)
    painter.drawText(
        QtCore.QRectF(x0, rect.top() + 28, pw, 18),
        QtCore.Qt.AlignCenter,
        "0 = Mean Shape  ·  Hover or click a subject to highlight / select",
    )

    # Vertical SD gridlines & bottom ticks
    ticks = list(range(-int(sd_lim), int(sd_lim) + 1))
    for tv in ticks:
        tx = sx(tv)
        is_zero = (tv == 0)
        pen = QtGui.QPen(zero_col if is_zero else grid_col, 1.6 if is_zero else 1.0)
        if is_zero:
            pen.setStyle(QtCore.Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(tx, y0), QtCore.QPointF(tx, y0 + ph))

        tf = QtGui.QFont()
        tf.setPointSize(9)
        tf.setBold(is_zero)
        painter.setFont(tf)
        painter.setPen(fg_col if is_zero else muted_col)
        lbl = "0 (Mean)" if is_zero else f"{tv:+d} SD"
        painter.drawText(QtCore.QRectF(tx - 34, y0 + ph + 6, 68, 18), QtCore.Qt.AlignCenter, lbl)

    ax_font = QtGui.QFont()
    ax_font.setPointSize(10)
    ax_font.setBold(True)
    painter.setFont(ax_font)
    painter.setPen(fg_col)
    painter.drawText(
        QtCore.QRectF(x0, y0 + ph + 28, pw, 22),
        QtCore.Qt.AlignCenter,
        "Standard Deviations from Mean Shape (SD)",
    )

    # Plot frame
    painter.setPen(QtGui.QPen(line_col, 1.2))
    painter.setBrush(QtCore.Qt.NoBrush)
    painter.drawRect(QtCore.QRectF(x0, y0, pw, ph))

    screen_pts = []
    sel_idx = int(data.get("selected_idx", -1))
    proj_sd = data.get("proj_scores_sd")

    lbl_font = QtGui.QFont()
    lbl_font.setPointSize(8)

    for m in range(k):
        cy = y0 + (m + 0.5) * eff_row_h
        if m > 0:
            sy_sep = y0 + m * eff_row_h
            painter.setPen(QtGui.QPen(grid_col, 1.0))
            painter.drawLine(QtCore.QPointF(x0, sy_sep), QtCore.QPointF(x0 + pw, sy_sep))

        # Horizontal PC number line
        painter.setPen(QtGui.QPen(line_col, 1.4))
        painter.drawLine(QtCore.QPointF(x0, cy), QtCore.QPointF(x0 + pw, cy))

        # Left PC label + variance %
        vp = float(data["var_pct"][m]) if m < len(data["var_pct"]) else 0.0
        pf = QtGui.QFont()
        pf.setPointSize(10)
        pf.setBold(True)
        painter.setFont(pf)
        painter.setPen(fg_col)
        painter.drawText(QtCore.QRectF(rect.left() + 6, cy - 15, ml - 16, 16), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"PC{m + 1}")
        painter.setFont(sub_font)
        painter.setPen(muted_col)
        painter.drawText(QtCore.QRectF(rect.left() + 6, cy + 1, ml - 16, 15), QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f"({vp:.1f}%)")

        vals = scores_sd[:, m]
        y_offs = _sd_line_y_offsets(vals, active_groups, uniq_g, lane_half)

        # Group mean ticks & +/-1 SD whiskers
        if uniq_g:
            n_g = len(uniq_g)
            spread = min(lane_half * 0.58, 14.0) if n_g > 1 else 0.0
            for gi, g in enumerate(uniq_g):
                idxs = [i for i in range(n_subj) if (active_groups[i] or "Unassigned") == g]
                if not idxs:
                    continue
                gvals = vals[idxs]
                gmean = float(np.mean(gvals))
                gsd = float(np.std(gvals, ddof=1)) if len(idxs) >= 2 else 0.0
                gy = cy + (((gi / float(n_g - 1)) * 2.0 - 1.0) * spread if n_g > 1 else 0.0)
                qc = QtGui.QColor(cmap[g])
                if gsd > 1e-6:
                    wcol = QtGui.QColor(qc)
                    wcol.setAlpha(130)
                    painter.setPen(QtGui.QPen(wcol, 2.5))
                    painter.drawLine(
                        QtCore.QPointF(sx(max(-sd_lim, gmean - gsd)), gy),
                        QtCore.QPointF(sx(min(sd_lim, gmean + gsd)), gy),
                    )
                mx = sx(gmean)
                painter.setPen(QtGui.QPen(qc, 2.4))
                painter.drawLine(QtCore.QPointF(mx, gy - 7.0), QtCore.QPointF(mx, gy + 7.0))

        # Subject markers (draw hovered/selected on top)
        draw_order = [i for i in range(n_subj) if i not in (sel_idx, hover_idx)]
        if 0 <= sel_idx < n_subj:
            draw_order.append(sel_idx)
        if 0 <= hover_idx < n_subj and hover_idx != sel_idx:
            draw_order.append(hover_idx)

        for i in draw_order:
            px = sx(vals[i])
            py = cy + y_offs[i]
            is_hi = (i == hover_idx or i == sel_idx)
            r = 7.0 if i == hover_idx else (6.5 if i == sel_idx else 5.0)
            pen_col = QtGui.QColor("#ffd700") if i == hover_idx else (fg_col if i == sel_idx else bg_col)
            painter.setPen(QtGui.QPen(pen_col, 2.2 if is_hi else 1.1))
            painter.setBrush(QtGui.QColor(per_col[i]))
            painter.drawEllipse(QtCore.QPointF(px, py), r, r)
            screen_pts.append((px, py, i))
            if show_labels and n_subj <= 24:
                painter.setFont(lbl_font)
                painter.setPen(fg_col if is_hi else muted_col)
                lbl_dy = -16.0 if (i % 2 == 0) else 7.0
                nm = str(data["subject_names"][i])[:16]
                painter.drawText(QtCore.QRectF(px - 44, py + lbl_dy, 88, 13), QtCore.Qt.AlignCenter, nm)

        # Projected subject diamond if present
        if proj_sd and m < len(proj_sd):
            px = sx(proj_sd[m])
            poly = QtGui.QPolygonF([
                QtCore.QPointF(px, cy - 7.0),
                QtCore.QPointF(px + 7.0, cy),
                QtCore.QPointF(px, cy + 7.0),
                QtCore.QPointF(px - 7.0, cy),
            ])
            painter.setPen(QtGui.QPen(fg_col, 1.4))
            painter.setBrush(QtGui.QColor("#ffd700"))
            painter.drawPolygon(poly)

    # Legend
    lx = x0 + pw + 16
    ly = y0 + 12
    if uniq_g:
        lf = QtGui.QFont()
        lf.setPointSize(10)
        lf.setBold(True)
        painter.setFont(lf)
        painter.setPen(fg_col)
        painter.drawText(QtCore.QPointF(lx, ly + 8), str(legend_title or "Groups")[:20])
        ly += 22
        painter.setFont(sub_font)
        for g in uniq_g:
            painter.setPen(QtGui.QPen(bg_col, 1.0))
            painter.setBrush(QtGui.QColor(cmap[g]))
            painter.drawEllipse(QtCore.QPointF(lx + 6, ly + 2), 5.0, 5.0)
            painter.setPen(fg_col)
            painter.drawText(QtCore.QPointF(lx + 18, ly + 6), str(g)[:18])
            ly += 19
        ly += 8
        painter.setPen(QtGui.QPen(muted_col, 2.2))
        painter.drawLine(QtCore.QPointF(lx, ly + 2), QtCore.QPointF(lx + 14, ly + 2))
        painter.setPen(QtGui.QPen(fg_col, 2.0))
        painter.drawLine(QtCore.QPointF(lx + 7, ly - 4), QtCore.QPointF(lx + 7, ly + 8))
        painter.setPen(muted_col)
        painter.drawText(QtCore.QPointF(lx + 18, ly + 6), "Mean ±1 SD")
        ly += 22
    if proj_sd:
        poly = QtGui.QPolygonF([
            QtCore.QPointF(lx + 6, ly - 4),
            QtCore.QPointF(lx + 12, ly + 2),
            QtCore.QPointF(lx + 6, ly + 8),
            QtCore.QPointF(lx, ly + 2),
        ])
        painter.setPen(QtGui.QPen(fg_col, 1.2))
        painter.setBrush(QtGui.QColor("#ffd700"))
        painter.drawPolygon(poly)
        painter.setFont(sub_font)
        painter.setPen(fg_col)
        painter.drawText(QtCore.QPointF(lx + 18, ly + 6), (data.get("proj_name") or "Projected")[:16])

    painter.restore()
    return screen_pts


# ---------------------------------------------------------------------------
# Headless Export Entry Point (Callable from HDA Button or Tests)
# ---------------------------------------------------------------------------

def export_pc_plots_to_dir(
    data,
    out_dir,
    pc_x=0,
    pc_y=1,
    color_by="group",
    show_labels=True,
    show_ellipses=True,
):
    """Export PC score CSV (with subject names, groups, SD & mm scores), SVG plots, and high-DPI PNG plots to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    csv_path = os.path.join(out_dir, "pc_scores_table.csv")
    write_pc_scores_csv(csv_path, data)
    written.append(csv_path)

    n_modes = int(data["n_modes"])
    pairs = []
    if n_modes >= 2:
        pairs.append((0, 1))
    if n_modes >= 3:
        pairs.append((0, 2))
    if n_modes >= 2 and (pc_x, pc_y) not in pairs and pc_x != pc_y and pc_x < n_modes and pc_y < n_modes:
        pairs.append((pc_x, pc_y))

    for ix, iy in pairs:
        stem = f"pc{ix + 1}_vs_pc{iy + 1}"
        svg_path = os.path.join(out_dir, f"{stem}.svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(render_pc_scatter_svg(
                data, pc_x=ix, pc_y=iy, color_by=color_by,
                show_labels=show_labels, show_ellipses=show_ellipses,
            ))
        written.append(svg_path)
        png_path = os.path.join(out_dir, f"{stem}.png")
        if _save_png_via_qimage(
            png_path, 1200, 880,
            lambda p, r, _ix=ix, _iy=iy: draw_pc_scatter(
                p, r, data, pc_x=_ix, pc_y=_iy, color_by=color_by,
                show_labels=show_labels, show_ellipses=show_ellipses, theme="light",
            ),
        ):
            written.append(png_path)

    if n_modes >= 1:
        sd_svg = os.path.join(out_dir, "pc_sd_lines.svg")
        with open(sd_svg, "w", encoding="utf-8") as f:
            f.write(render_pc_sd_line_svg(
                data, max_pcs=min(6, n_modes), color_by=color_by, show_labels=show_labels,
            ))
        written.append(sd_svg)
        sd_png = os.path.join(out_dir, "pc_sd_lines.png")
        sd_h = max(560, 140 + min(6, n_modes) * 115)
        if _save_png_via_qimage(
            sd_png, 1280, sd_h,
            lambda p, r: draw_pc_sd_line(
                p, r, data, max_pcs=min(6, n_modes), color_by=color_by,
                show_labels=show_labels, theme="light",
            ),
        ):
            written.append(sd_png)

    scree_svg = os.path.join(out_dir, "scree_plot.svg")
    with open(scree_svg, "w", encoding="utf-8") as f:
        f.write(render_scree_svg(data))
    written.append(scree_svg)
    scree_png = os.path.join(out_dir, "scree_plot.png")
    if _save_png_via_qimage(scree_png, 1200, 760, lambda p, r: draw_scree_plot(p, r, data, theme="light")):
        written.append(scree_png)

    if n_modes >= 2:
        pp_svg = os.path.join(out_dir, "pc_pairplot.svg")
        with open(pp_svg, "w", encoding="utf-8") as f:
            f.write(render_pc_pairplot_svg(data, max_pcs=min(3, n_modes), color_by=color_by, show_ellipses=show_ellipses))
        written.append(pp_svg)
        pp_png = os.path.join(out_dir, "pc_pairplot.png")
        if _save_png_via_qimage(
            pp_png, 1200, 1200,
            lambda p, r: draw_pc_pairplot(p, r, data, max_pcs=min(3, n_modes), color_by=color_by, show_ellipses=show_ellipses, theme="light"),
        ):
            written.append(pp_png)

    return written


# ---------------------------------------------------------------------------
# Interactive Houdini Floating Window & Button Callbacks
# ---------------------------------------------------------------------------

def _make_pc_plot_window(node):
    QtCore, QtGui, QtWidgets = _import_pyside()
    if QtWidgets is None:
        raise RuntimeError("PySide6 is not available in this Python environment.")

    class _ChartCanvas(QtWidgets.QWidget):
        def __init__(self, parent_win):
            super().__init__(parent_win)
            self._win = parent_win
            self._screen_pts = []
            self._hover_idx = -1
            self.setMouseTracking(True)
            self.setMinimumSize(640, 480)

        def paintEvent(self, event):
            painter = QtGui.QPainter(self)
            data = self._win.data
            if data is None:
                painter.fillRect(self.rect(), QtGui.QColor("#1e2024"))
                painter.setPen(QtGui.QColor("#cccccc"))
                painter.drawText(self.rect(), QtCore.Qt.AlignCenter, "No SSM loaded. Run Atlas & SSM first.")
                painter.end()
                return
            ptype = self._win.plot_type_cb.currentData()
            self._screen_pts = []
            if ptype == "scree":
                draw_scree_plot(painter, self.rect(), data, theme="dark")
            elif ptype == "sd_line":
                self._screen_pts = draw_pc_sd_line(
                    painter, self.rect(), data, max_pcs=6,
                    color_by=self._win.color_cb.currentData(),
                    show_labels=self._win.lbl_chk.isChecked(),
                    hover_idx=self._hover_idx,
                    theme="dark",
                )
            elif ptype == "pairplot":
                draw_pc_pairplot(
                    painter, self.rect(), data, max_pcs=3,
                    color_by=self._win.color_cb.currentData(),
                    show_ellipses=self._win.ell_chk.isChecked(),
                    theme="dark",
                )
            else:
                self._screen_pts = draw_pc_scatter(
                    painter, self.rect(), data,
                    pc_x=self._win.pcx_sb.value() - 1,
                    pc_y=self._win.pcy_sb.value() - 1,
                    color_by=self._win.color_cb.currentData(),
                    show_labels=self._win.lbl_chk.isChecked(),
                    show_ellipses=self._win.ell_chk.isChecked(),
                    hover_idx=self._hover_idx,
                    theme="dark",
                )
            painter.end()

        def _hit_test(self, pos):
            best_i, best_d2 = -1, 14.0 * 14.0
            mx, my = float(pos.x()), float(pos.y())
            for sx, sy, idx in self._screen_pts:
                d2 = (sx - mx) ** 2 + (sy - my) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i = idx
            return best_i

        def mouseMoveEvent(self, event):
            pos = event.position() if hasattr(event, "position") else event.pos()
            idx = self._hit_test(pos)
            if idx != self._hover_idx:
                self._hover_idx = idx
                self.update()
            if idx >= 0 and self._win.data is not None:
                d = self._win.data
                sc = d["scores"][idx]
                sc_sd = d["scores_sd"][idx] if d.get("scores_sd") is not None else None
                active_groups, _ = _resolve_active_groups(d, self._win.color_cb.currentData())
                g = (active_groups[idx] if idx < len(active_groups) else "") or "—"
                if sc_sd is not None:
                    pcs = "\n".join(
                        f"PC{k + 1}: {sc_sd[k]:+.2f} SD ({sc[k]:+.2f} mm)"
                        for k in range(min(4, len(sc)))
                    )
                else:
                    pcs = ", ".join(f"PC{k + 1}={sc[k]:+.2f}" for k in range(min(3, len(sc))))
                tip = f"[{idx}] {d['subject_names'][idx]}\nGroup: {g}\n{pcs}\n(Click to select in viewport)"
                gpos = event.globalPosition().toPoint() if hasattr(event, "globalPosition") else event.globalPos()
                QtWidgets.QToolTip.showText(gpos, tip, self)
            else:
                QtWidgets.QToolTip.hideText()

        def mousePressEvent(self, event):
            if event.button() == QtCore.Qt.LeftButton:
                pos = event.position() if hasattr(event, "position") else event.pos()
                idx = self._hit_test(pos)
                if idx >= 0 and self._win.node is not None:
                    p = self._win.node.parm("atlas_subject_idx")
                    if p is not None:
                        p.set(int(idx))
                    if self._win.data is not None:
                        self._win.data["selected_idx"] = int(idx)
                    self.update()

    class _PCPlotWindow(QtWidgets.QWidget):
        def __init__(self, target_node):
            parent = hou.qt.mainWindow() if (hou is not None and hasattr(hou, "qt")) else None
            super().__init__(parent, QtCore.Qt.Window)
            self.node = target_node
            self.data = None
            self.setWindowTitle(f"IMS PC Score Plots — {target_node.name()}")
            self.resize(920, 660)

            root = QtWidgets.QVBoxLayout(self)
            bar = QtWidgets.QHBoxLayout()

            self.plot_type_cb = QtWidgets.QComboBox()
            self.plot_type_cb.addItem("PC Score Scatter", "scatter")
            self.plot_type_cb.addItem("PC Score Line (−3 to +3 SD)", "sd_line")
            self.plot_type_cb.addItem("Scree & Cumulative Variance", "scree")
            self.plot_type_cb.addItem("PC1–PC3 Pair-Plot", "pairplot")
            bar.addWidget(self.plot_type_cb)

            bar.addWidget(QtWidgets.QLabel("X: PC"))
            self.pcx_sb = QtWidgets.QSpinBox()
            self.pcx_sb.setRange(1, 12)
            bar.addWidget(self.pcx_sb)

            bar.addWidget(QtWidgets.QLabel("Y: PC"))
            self.pcy_sb = QtWidgets.QSpinBox()
            self.pcy_sb.setRange(1, 12)
            bar.addWidget(self.pcy_sb)

            self.color_cb = QtWidgets.QComboBox()
            self.color_cb.addItem("Color: Group (Factor A)", "group")
            self.color_cb.addItem("Color: Group (Factor B)", "group_b")
            self.color_cb.addItem("Color: Group (A × B)", "group_ab")
            self.color_cb.addItem("Color: Uniform", "none")
            bar.addWidget(self.color_cb)

            self.lbl_chk = QtWidgets.QCheckBox("Labels")
            self.ell_chk = QtWidgets.QCheckBox("95% Ellipses")
            bar.addWidget(self.lbl_chk)
            bar.addWidget(self.ell_chk)

            btn_ref = QtWidgets.QPushButton("Refresh")
            btn_exp = QtWidgets.QPushButton("Export Plots")
            bar.addWidget(btn_ref)
            bar.addWidget(btn_exp)
            root.addLayout(bar)

            self.canvas = _ChartCanvas(self)
            root.addWidget(self.canvas, 1)

            self.sync_from_node()
            self.plot_type_cb.currentIndexChanged.connect(self._on_controls_changed)
            self.pcx_sb.valueChanged.connect(self.canvas.update)
            self.pcy_sb.valueChanged.connect(self.canvas.update)
            self.color_cb.currentIndexChanged.connect(self._on_controls_changed)
            self.lbl_chk.toggled.connect(self.canvas.update)
            self.ell_chk.toggled.connect(self.canvas.update)
            btn_ref.clicked.connect(self.sync_from_node)
            btn_exp.clicked.connect(lambda: export_pc_plots_button({"node": self.node}))

        def _on_controls_changed(self):
            pt = self.plot_type_cb.currentData()
            self.pcx_sb.setEnabled(pt == "scatter")
            self.pcy_sb.setEnabled(pt == "scatter")
            self.color_cb.setEnabled(pt != "scree")
            self.lbl_chk.setEnabled(pt in ("scatter", "sd_line"))
            self.ell_chk.setEnabled(pt in ("scatter", "pairplot") and self.color_cb.currentData() != "none")
            self.canvas.update()

        def sync_from_node(self):
            n = self.node
            self.data = gather_pc_plot_data(n)
            pt = n.parm("pc_plot_type").evalAsString() if n.parm("pc_plot_type") else "scatter"
            i_pt = self.plot_type_cb.findData(pt)
            if i_pt >= 0:
                self.plot_type_cb.setCurrentIndex(i_pt)
            max_m = max(2, int(self.data["n_modes"])) if self.data else 6
            self.pcx_sb.setMaximum(max_m)
            self.pcy_sb.setMaximum(max_m)
            self.pcx_sb.setValue(int(n.evalParm("pc_x_axis")) if n.parm("pc_x_axis") else 1)
            self.pcy_sb.setValue(int(n.evalParm("pc_y_axis")) if n.parm("pc_y_axis") else 2)
            cb = n.parm("pc_color_by").evalAsString() if n.parm("pc_color_by") else "group"
            i_cb = self.color_cb.findData(cb)
            if i_cb >= 0:
                self.color_cb.setCurrentIndex(i_cb)
            self.lbl_chk.setChecked(bool(n.evalParm("pc_show_labels")) if n.parm("pc_show_labels") else True)
            self.ell_chk.setChecked(bool(n.evalParm("pc_show_ellipses")) if n.parm("pc_show_ellipses") else True)
            self._on_controls_changed()

    return _PCPlotWindow(node)


def show_pc_plot_button(kwargs):
    """Open (or refresh and raise) the interactive PC score plot window."""
    node = kwargs["node"]
    data = gather_pc_plot_data(node)
    if data is None:
        if hou is not None:
            hou.ui.displayMessage("No loaded SSM found. Run Cohort Atlas & SSM (or Load Saved SSM) first.")
        return
    sid = node.sessionId()
    win = _PC_PLOT_WINDOWS.get(sid)
    if win is None:
        win = _make_pc_plot_window(node)
        _PC_PLOT_WINDOWS[sid] = win
    else:
        win.sync_from_node()
    win.show()
    win.raise_()
    win.activateWindow()


def export_pc_plots_button(kwargs):
    """Export PC scatter, scree, pair-plot (SVG + PNG) and pc_scores_table.csv into <atlas_dir>/plots/."""
    node = kwargs["node"]
    data = gather_pc_plot_data(node)
    if data is None:
        if hou is not None:
            hou.ui.displayMessage("No loaded SSM found. Run Cohort Atlas & SSM (or Load Saved SSM) first.")
        return
    out_dir = os.path.join(data["atlas_dir"], "plots")
    pc_x = max(0, int(node.evalParm("pc_x_axis")) - 1) if node.parm("pc_x_axis") else 0
    pc_y = max(0, int(node.evalParm("pc_y_axis")) - 1) if node.parm("pc_y_axis") else 1
    color_by = node.parm("pc_color_by").evalAsString() if node.parm("pc_color_by") else "group"
    show_labels = bool(node.evalParm("pc_show_labels")) if node.parm("pc_show_labels") else True
    show_ellipses = bool(node.evalParm("pc_show_ellipses")) if node.parm("pc_show_ellipses") else True

    written = export_pc_plots_to_dir(
        data, out_dir, pc_x=pc_x, pc_y=pc_y,
        color_by=color_by, show_labels=show_labels, show_ellipses=show_ellipses,
    )
    msg = f"Exported {len(written)} PC plot file(s) -> {out_dir}"
    if node.parm("status") is not None:
        node.parm("status").set(msg)
    if hou is not None and hou.isUIAvailable():
        hou.ui.displayMessage(msg)
