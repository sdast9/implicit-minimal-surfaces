#!/usr/bin/env python3
"""Multi-Object / Multi-Domain Joint Statistical Shape Model (SSM) builder.

Combines 2 or more independently built single-part Atlas folders (for example,
femur + tibia, bladder + urethra, or left + right organ pairs) into a unified
joint Statistical Shape Model that captures both individual shape variation and
inter-object relative pose / coupling.
"""

import argparse
import importlib.util
import csv
import json
import os
import struct
import sys

import numpy as np

# Resolve exactly the statistics implementation shipped with this checkout.
# An unrelated parent module or sys.modules cache must never decide eligibility.
_CORE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
                          "houdini_hda", "src", "ims_stats_core.py")
_spec = importlib.util.spec_from_file_location("_ims_local_stats_core", _CORE_PATH)
if _spec is None or _spec.loader is None or not os.path.isfile(_CORE_PATH):
    raise ImportError(f"Missing checkout statistics module: {_CORE_PATH}")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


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
    raw = np.asarray(X_raw, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 3 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite (N, V, 3) joint coordinates")
    centered = raw - raw.mean(axis=1, keepdims=True)
    sizes = np.linalg.norm(centered, axis=(1, 2))
    if np.any(sizes <= 1e-12) or not np.isfinite(sizes).all():
        raise ValueError("Degenerate assembly")
    ref_scale = float(sizes.mean())
    # A real assembly is a stable initial frame even if raw poses cancel.
    ref = centered[0] * (ref_scale / sizes[0] if allow_scale else 1.0)
    for _ in range(max_iters):
        next_ref = np.mean([_umeyama_align(x, ref, allow_scale)[0] for x in raw], axis=0)
        next_ref -= next_ref.mean(axis=0)
        size = np.linalg.norm(next_ref)
        if not np.isfinite(size) or size <= 1e-12:
            raise ValueError("Degenerate joint reference")
        if allow_scale:
            next_ref *= ref_scale / size
        change = np.linalg.norm(next_ref - ref) / np.linalg.norm(ref)
        ref = next_ref
        if change < tol:
            break
    else:
        raise ValueError("Joint Procrustes alignment did not converge")

    # Each exported transform maps the original points directly to the final
    # frame. The normalized reference is generally not the sample PCA mean.
    aligned = np.empty_like(raw)
    transforms = []
    for i, shape in enumerate(raw):
        aligned[i], s, R, t = _umeyama_align(shape, ref, allow_scale)
        if not np.isfinite(s) or s <= 1e-12:
            raise ValueError("Noninvertible Procrustes scale")
        transforms.append({"scale": s, "rotation": R.ravel().tolist(), "translation": t.tolist()})
    return aligned, aligned.mean(axis=0), transforms, ref_scale


def _invert_procrustes(pts, tf):
    """Invert forward Procrustes transform y = s R x + t -> x = (1/s) R^T (y - t)."""
    if not isinstance(tf, dict) or not {"scale", "rotation", "translation"} <= tf.keys():
        raise ValueError("Missing complete Procrustes transform")
    s = float(tf["scale"])
    R = np.asarray(tf["rotation"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(tf["translation"], dtype=np.float64)
    if (not np.isfinite(s) or s <= 1e-12 or t.shape != (3,) or not np.isfinite(t).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(R) <= 0):
        raise ValueError("Invalid Procrustes transform")
    return ((pts - t) @ R) / s


def _load_part_atlas(part_name, part_dir, invert_procrustes=True):
    """Load per-subject resampled meshes and transforms for one anatomical part."""
    bundle = core.load_atlas_bundle_from_disk(part_dir)
    meshes, qa = {}, {}
    for entry, pts in zip(bundle["entries"], bundle["X_all"]):
        name = entry["name"]
        transform = entry["report"].get("procrustesTransform")
        if invert_procrustes:
            pts = _invert_procrustes(pts, transform)
        meshes[name] = pts
        qa[name] = entry["report"]["qa"]
    return {"name": part_name, "dir": part_dir, "faces": bundle["tmpl"]["faces"],
            "meshes": meshes, "qa": qa}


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
    if any("/" in s or "\\" in s or os.path.splitdrive(s)[0] for s in shared):
        raise ValueError("Expected joint subject names without directories")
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
    # An exactly null mode has no meaningful standardized score.
    K_max = max(0, min(N - 1, int(np.count_nonzero(S > 0))))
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

    if any(os.path.lexists(os.path.join(out_dir, filename)) for filename in
           ("atlas_report.json", "atlas_manifest.json", "ssm_modes.bin", "atlas_template.vtk", "subjects",
            "pca_modes", "joint_mean.vtk", "joint_pc_scores.csv", "joint_ssm_model.json",
            "ssm_model.json")):
        raise FileExistsError("Use a fresh output directory for the joint atlas")
    os.makedirs(out_dir, exist_ok=True)
    subj_out_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_out_dir)
    modes_dir = os.path.join(out_dir, "pca_modes")
    os.makedirs(modes_dir)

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

    atlas_report = {"multiPart": True, "partsChecked": True, "jointGate": 2, "shapeSpace": allow_scale,
                    "parts": part_offsets, "subjects": []}
    for i, name in enumerate(shared):
        warnings = [f"{p['name']}: {msg}" for p in parts
                    for msg in p["qa"][name].get("warnings", [])]
        warn = any(p["qa"][name]["status"] == "WARN" for p in parts)
        atlas_report["subjects"].append({
            "name": name, "procrustesTransform": gpa_transforms[i],
            "qa": {"status": "WARN" if warn else "PASS", "failures": [], "warnings": warnings}
        })
    scores_csv = os.path.join(out_dir, "joint_pc_scores.csv")
    with open(scores_csv, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject"] + [f"PC{k + 1}" for k in range(K_max)])
        for i, sname in enumerate(shared):
            w.writerow([sname] + [f"{float(scores[i, k]):.6f}" for k in range(K_max)])

    # Publish the manifest only after the report and all model files have closed.
    with open(os.path.join(out_dir, "atlas_report.json"), "x", encoding="utf-8") as f:
        json.dump(atlas_report, f, indent=2)
    with open(os.path.join(out_dir, "atlas_manifest.json"), "x", encoding="utf-8") as f:
        json.dump(core.atlas_manifest(out_dir, atlas_report), f, indent=2)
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
