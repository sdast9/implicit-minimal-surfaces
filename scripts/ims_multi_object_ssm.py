#!/usr/bin/env python3
"""Multi-Object / Multi-Domain Joint Statistical Shape Model (SSM) builder.

Combines 2 or more independently built single-part Atlas folders (for example,
femur + tibia, bladder + urethra, or left + right organ pairs) into a unified
joint Statistical Shape Model that captures both individual shape variation and
inter-object relative pose / coupling.
"""

import argparse
import csv
import json
import os
import struct
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_SRC_DIRS = [
    os.path.normpath(os.path.join(_THIS_DIR, "..", "houdini_hda", "src")),
    os.path.normpath(os.path.join(_THIS_DIR, "..", "..", "houdini_hda", "src")),
]
for _d in _CANDIDATE_SRC_DIRS:
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
        break

import ims_stats_core as core  # noqa: E402


def _umeyama_align(src, dst, allow_scale=True):
    """Align src (V, 3) onto dst (V, 3) minimizing ||s R src + t - dst||_F^2."""
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / max(src.shape[0], 1)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    if allow_scale:
        var_s = float(np.sum(sc * sc)) / max(src.shape[0], 1)
        scale = float(np.sum(S * np.diag(D))) / max(var_s, 1e-12)
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    aligned = scale * (src @ R.T) + t
    return aligned, scale, R, t


def _run_shared_gpa(X_raw, allow_scale=True, max_iters=15, tol=1e-6):
    """Run Generalized Procrustes Analysis across (N, V, 3) assemblies."""
    N, V, _ = X_raw.shape
    X = X_raw.astype(np.float64).copy()
    for i in range(N):
        X[i] -= np.mean(X[i], axis=0)
        if allow_scale:
            cs = float(np.sqrt(np.sum(X[i] * X[i])))
            if cs > 1e-12:
                X[i] /= cs

    mean_shape = np.mean(X, axis=0)
    if allow_scale:
        cs_m = float(np.sqrt(np.sum(mean_shape * mean_shape)))
        if cs_m > 1e-12:
            mean_shape /= cs_m

    mean_raw_cs = float(np.mean([
        np.sqrt(np.sum((X_raw[i] - np.mean(X_raw[i], axis=0)) ** 2))
        for i in range(N)
    ]))

    transforms = []
    for _ in range(max_iters):
        new_X = np.empty_like(X)
        cur_tf = []
        for i in range(N):
            al, s, R, t = _umeyama_align(X[i], mean_shape, allow_scale=allow_scale)
            new_X[i] = al
            cur_tf.append({"scale": float(s), "rotation": R.reshape(-1).tolist(), "translation": t.tolist()})
        new_mean = np.mean(new_X, axis=0)
        if allow_scale:
            cs_m = float(np.sqrt(np.sum(new_mean * new_mean)))
            if cs_m > 1e-12:
                new_mean /= cs_m
        shift = float(np.linalg.norm(new_mean - mean_shape))
        X = new_X
        mean_shape = new_mean
        transforms = cur_tf
        if shift < tol:
            break

    if allow_scale and mean_raw_cs > 1e-12:
        X = X * mean_raw_cs
        mean_shape = mean_shape * mean_raw_cs

    return X, mean_shape, transforms, mean_raw_cs


def _invert_procrustes(pts, tf):
    """Invert forward Procrustes transform y = s R x + t -> x = (1/s) R^T (y - t)."""
    if not isinstance(tf, dict):
        return pts
    s = float(tf.get("scale", 1.0))
    if abs(s) < 1e-12:
        s = 1.0
    R_raw = tf.get("rotation")
    t_raw = tf.get("translation", [0.0, 0.0, 0.0])
    if R_raw is None or len(R_raw) != 9:
        return pts
    R = np.asarray(R_raw, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_raw, dtype=np.float64).reshape(3)
    return ((pts - t) @ R) / s


def _load_part_atlas(part_name, part_dir, invert_procrustes=True):
    """Load per-subject resampled meshes and transforms for one anatomical part."""
    tpl_path = os.path.join(part_dir, "atlas_template.vtk")
    if not os.path.isfile(tpl_path):
        raise FileNotFoundError(f"Missing atlas_template.vtk in part '{part_name}': {part_dir}")
    tpl_mesh = core.read_vtk_polydata_standalone(tpl_path)
    faces = tpl_mesh["faces"]

    tf_by_subj = {}
    rep_path = os.path.join(part_dir, "atlas_report.json")
    if os.path.isfile(rep_path):
        with open(rep_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        for rec in rep.get("subjects", []):
            name = rec.get("name") or rec.get("subject") or ""
            if name and isinstance(rec.get("procrustesTransform"), dict):
                tf_by_subj[name] = rec["procrustesTransform"]

    subj_dir = os.path.join(part_dir, "subjects")
    if not os.path.isdir(subj_dir):
        raise FileNotFoundError(f"Missing subjects/ folder in part '{part_name}': {part_dir}")

    meshes = {}
    for fname in sorted(os.listdir(subj_dir)):
        if not fname.endswith("_resampled.vtk"):
            continue
        sname = fname[:-len("_resampled.vtk")]
        pts = core.read_vtk_polydata_standalone(os.path.join(subj_dir, fname))["points"]
        if invert_procrustes and sname in tf_by_subj:
            pts = _invert_procrustes(pts, tf_by_subj[sname])
        meshes[sname] = pts

    if not meshes:
        raise ValueError(f"No *_resampled.vtk meshes found in {subj_dir}")

    return {"name": part_name, "dir": part_dir, "faces": faces, "meshes": meshes}


def _write_ssm_modes_bin(
    path, mean_pts, pw_var, pw_rms, modes_flat, eigenvalues, explained, cumulative,
    pc_scores, subject_names, shape_space=True, ref_scale=1.0
):
    """Write canonical SSM1 binary compatible with ims_stats_core.load_ssm_model_standalone."""
    nV = int(mean_pts.shape[0])
    nSub = int(len(subject_names))
    nM = int(modes_flat.shape[0])
    with open(path, "wb") as f:
        f.write(b"SSM1")
        f.write(struct.pack("<III", nV, nSub, nM))
        f.write(struct.pack("<B", 1 if shape_space else 0))
        f.write(struct.pack("<d", float(ref_scale)))
        for sname in subject_names:
            b = sname.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(np.asarray(mean_pts, dtype="<f8").reshape(nV, 3).tobytes())
        f.write(np.asarray(pw_var, dtype="<f8").reshape(nV).tobytes())
        f.write(np.asarray(pw_rms, dtype="<f8").reshape(nV).tobytes())
        if nM > 0:
            f.write(np.asarray(modes_flat, dtype="<f8").reshape(nM, nV, 3).tobytes())
            f.write(np.asarray(eigenvalues, dtype="<f8").reshape(nM).tobytes())
            f.write(np.asarray(explained, dtype="<f8").reshape(nM).tobytes())
            f.write(np.asarray(cumulative, dtype="<f8").reshape(nM).tobytes())
            # Stored as (nM, nSub) row-major so reader's .reshape(nM, nSub).T gives (nSub, nM)
            f.write(np.asarray(pc_scores, dtype="<f8").reshape(nSub, nM).T.copy().tobytes())


def build_multi_object_ssm(
    part_specs,
    out_dir,
    space="shape",
    invert_procrustes=True,
    export_modes=5,
    export_sd=2.0,
):
    """Build a joint Multi-Object SSM from [(part_name, part_dir), ...]."""
    if len(part_specs) < 2:
        raise ValueError("Multi-Object SSM requires at least 2 parts.")

    parts = [_load_part_atlas(name, pdir, invert_procrustes=invert_procrustes) for name, pdir in part_specs]

    shared = sorted(set.intersection(*(set(p["meshes"].keys()) for p in parts)))
    if len(shared) < 2:
        counts = ", ".join(f"{p['name']}={len(p['meshes'])}" for p in parts)
        raise ValueError(
            f"Need at least 2 shared subjects across all parts; found {len(shared)} ({counts})."
        )

    part_offsets = []
    combined_faces = []
    part_ids = []
    v_offset = 0
    for pidx, p in enumerate(parts):
        v_count = p["meshes"][shared[0]].shape[0]
        part_offsets.append({"part_id": pidx, "name": p["name"], "v_start": v_offset, "v_count": v_count})
        combined_faces.append(p["faces"] + v_offset)
        part_ids.append(np.full(v_count, float(pidx), dtype=np.float64))
        v_offset += v_count

    faces_all = np.vstack(combined_faces).astype(np.int32)
    part_id_arr = np.concatenate(part_ids)
    V_total = int(v_offset)
    N = len(shared)

    X_raw = np.empty((N, V_total, 3), dtype=np.float64)
    for i, sname in enumerate(shared):
        X_raw[i] = np.vstack([p["meshes"][sname] for p in parts])

    allow_scale = (space == "shape")
    X_aligned, mean_pts, gpa_transforms, ref_scale = _run_shared_gpa(X_raw, allow_scale=allow_scale)

    # Joint PCA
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
    scores = D @ Vt.T  # (N, K_max)

    disp_sq = np.sum((X_aligned - mean_pts[None, :, :]) ** 2, axis=2)  # (N, V)
    pw_var = np.sum(disp_sq, axis=0) / max(N - 1, 1)
    pw_rms = np.sqrt(np.mean(disp_sq, axis=0))

    os.makedirs(out_dir, exist_ok=True)
    subj_out_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_out_dir, exist_ok=True)
    modes_dir = os.path.join(out_dir, "pca_modes")
    os.makedirs(modes_dir, exist_ok=True)

    mean_scalars = {"part_id": part_id_arr, "rms_displacement_mm": pw_rms}
    core.write_vtk_polydata_standalone(os.path.join(out_dir, "joint_mean.vtk"), mean_pts, faces_all, scalars=mean_scalars)
    core.write_vtk_polydata_standalone(os.path.join(out_dir, "atlas_template.vtk"), mean_pts, faces_all, scalars=mean_scalars)

    for i, sname in enumerate(shared):
        svtk = os.path.join(subj_out_dir, f"{sname}_resampled.vtk")
        core.write_vtk_polydata_standalone(svtk, X_aligned[i], faces_all, scalars={"part_id": part_id_arr})

    _write_ssm_modes_bin(
        os.path.join(out_dir, "ssm_modes.bin"),
        mean_pts, pw_var, pw_rms, Vt, eigvals, var_ratio, cum_var, scores, shared,
        shape_space=allow_scale, ref_scale=ref_scale,
    )

    n_exp = min(K_max, max(0, int(export_modes)))
    for k in range(n_exp):
        mode_vec = Vt[k].reshape(V_total, 3)
        for sign, tag in ((-1.0, "minus"), (1.0, "plus")):
            pts_k = mean_pts + (sign * export_sd * stddevs[k]) * mode_vec
            disp_k = np.linalg.norm(pts_k - mean_pts, axis=1)
            mvtk = os.path.join(modes_dir, f"joint_mode_{k + 1:02d}_{tag}{int(round(export_sd))}sd.vtk")
            core.write_vtk_polydata_standalone(
                mvtk, pts_k, faces_all, scalars={"part_id": part_id_arr, "mode_displacement_mm": disp_k}
            )

    model_json = {
        "n_subjects": N,
        "n_vertices": V_total,
        "n_faces": int(faces_all.shape[0]),
        "space": space,
        "invert_procrustes": bool(invert_procrustes),
        "parts": part_offsets,
        "subjects": shared,
        "n_modes": K_max,
        "eigenvalues": [float(v) for v in eigvals],
        "stddevs": [float(v) for v in stddevs],
        "explained_variance_ratio": [float(v) for v in var_ratio],
        "cumulative_variance_ratio": [float(v) for v in cum_var],
    }
    with open(os.path.join(out_dir, "joint_ssm_model.json"), "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2)
    with open(os.path.join(out_dir, "ssm_model.json"), "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2)

    atlas_report = {
        "subjects": [
            {"name": shared[i], "procrustesTransform": gpa_transforms[i]}
            for i in range(N)
        ]
    }
    with open(os.path.join(out_dir, "atlas_report.json"), "w", encoding="utf-8") as f:
        json.dump(atlas_report, f, indent=2)

    scores_csv = os.path.join(out_dir, "joint_pc_scores.csv")
    with open(scores_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject"] + [f"PC{k + 1}" for k in range(K_max)])
        for i, sname in enumerate(shared):
            w.writerow([sname] + [f"{float(scores[i, k]):.6f}" for k in range(K_max)])

    return model_json


def _parse_part_arg(spec):
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"Expected NAME:DIR for --part, got '{spec}'")
    name, path = spec.split(":", 1)
    name = name.strip()
    path = os.path.abspath(path.strip())
    if not name or not os.path.isdir(path):
        raise argparse.ArgumentTypeError(f"Invalid part spec '{spec}' (directory must exist).")
    return (name, path)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="ims_multi_object_ssm",
        description="Build a Multi-Object / Multi-Domain Joint SSM from 2+ single-part Atlas folders.",
    )
    p.add_argument(
        "--part",
        action="append",
        required=True,
        type=_parse_part_arg,
        help="Anatomical part as NAME:ATLAS_DIR (repeat 2+ times).",
    )
    p.add_argument("--out", required=True, help="Output directory for the joint multi-object SSM.")
    p.add_argument("--space", choices=["shape", "form"], default="shape", help="Shared GPA space (default: shape).")
    p.add_argument(
        "--no-invert-procrustes",
        action="store_true",
        help="Do not invert per-part procrustesTransform.",
    )
    p.add_argument("--export-modes", type=int, default=5, help="Number of joint PCA mode VTK pairs to export.")
    p.add_argument("--export-sd", type=float, default=2.0, help="SD excursion for exported mode VTKs.")
    p.add_argument("--csv", default="", help="Optional design CSV to immediately run Group Stats on the joint SSM.")
    p.add_argument("--design", choices=["one_way", "two_way"], default="one_way")
    p.add_argument("--n-perms", type=int, default=500)
    args = p.parse_args(argv)

    model = build_multi_object_ssm(
        args.part,
        args.out,
        space=args.space,
        invert_procrustes=(not args.no_invert_procrustes),
        export_modes=args.export_modes,
        export_sd=args.export_sd,
    )

    print(
        f"Built Multi-Object Joint SSM: {len(model['parts'])} parts, "
        f"N={model['n_subjects']} subjects, V={model['n_vertices']} vertices, "
        f"{model['n_modes']} modes ({model['space']} space)."
    )
    for k in range(min(5, model["n_modes"])):
        print(
            f"  Joint PC{k + 1}: {100.0 * model['explained_variance_ratio'][k]:.1f}% "
            f"(cum {100.0 * model['cumulative_variance_ratio'][k]:.1f}%)"
        )

    if args.csv:
        bundle = core.load_atlas_bundle_from_disk(args.out)
        raw_rows = core.load_design_rows_from_csv_core(args.csv)
        by_name = {r["name"]: r for r in raw_rows}
        rows_inc = []
        inc_idx = []
        for idx, ent in enumerate(bundle["entries"]):
            r = by_name.get(ent["name"])
            if r is not None and r.get("include", True):
                rc = dict(r)
                rc["idx"] = idx
                rows_inc.append(rc)
                inc_idx.append(idx)
        X_inc = bundle["X_all"][inc_idx]
        gs = core.run_group_stats_core(
            X_inc, bundle["tmpl"]["points"], bundle["tmpl"]["faces"], bundle["ssm"], rows_inc,
            atlas_dir=bundle["atlas_dir"], n_total=len(bundle["entries"]),
            design_mode=args.design, n_perms=args.n_perms,
        )
        print("\n" + core.format_group_stats_report_core(gs))
        core.export_group_stats_bundle(gs, os.path.join(args.out, "group_stats_export"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
