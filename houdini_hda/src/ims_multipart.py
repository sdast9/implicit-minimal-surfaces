"""End-to-end Multi-Part / Multi-Object geometry splitting, combining, and Joint SSM builder.

Bundled into the ImplicitMinimalSurfaces HDA PythonModule (and importable standalone for testing).
Handles:
  1. Splitting Houdini geometry (or NumPy point/face arrays) into named parts by a primitive
     attribute (e.g. 'name' or 'part') or by connected components.
  2. Writing per-part OBJ meshes for the C++ implicit-minimal-matcher solver.
  3. Combining per-part pairwise registration outputs (mapped meshes, morph frames, metrics, QA).
  4. Combining 2+ per-part Atlas folders into a unified Joint Statistical Shape Model
     (shared Procrustes alignment + joint PCA) in standard atlas_template.vtk / ssm_modes.bin
     format so all HDA PCA sliders, QA views, and group statistics work seamlessly.
"""

from collections import deque
import csv
import json
import os
import struct
import numpy as np

try:
    import hou
except ImportError:
    hou = None


def _sanitize_part_name(raw_name, fallback="part"):
    s = str(raw_name).strip()
    if not s:
        return fallback
    cleaned = "".join(c if (c.isalnum() or c in "_-") else "_" for c in s)
    cleaned = cleaned.strip("_")
    return cleaned if cleaned else fallback


def _extract_compact_submesh(pts, faces, face_indices):
    """Extract a submesh for the given face indices with compact [0..V_sub-1] vertex indexing."""
    sub_f = faces[np.asarray(face_indices, dtype=np.int32)]
    uniq_v = np.unique(sub_f.reshape(-1))
    remap = np.full(len(pts), -1, dtype=np.int32)
    remap[uniq_v] = np.arange(len(uniq_v), dtype=np.int32)
    compact_pts = pts[uniq_v].copy()
    compact_faces = remap[sub_f]
    return compact_pts, compact_faces, uniq_v


def split_mesh_arrays_into_parts(pts, faces, prim_labels=None):
    """Split (pts, faces) into a deterministic list of part dicts.

    If prim_labels is provided (length == len(faces)) and contains at least one non-empty label,
    faces are grouped by label (sorted alphabetically for consistent matching across inputs).
    Otherwise, faces are split into connected components ordered by decreasing triangle count
    ('part_00', 'part_01', ...).
    """
    V = np.asarray(pts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int32)
    if len(V) == 0 or len(F) == 0:
        return []

    use_labels = False
    if prim_labels is not None and len(prim_labels) == len(F):
        non_empty = [str(lb).strip() for lb in prim_labels if str(lb).strip() != ""]
        if non_empty:
            use_labels = True

    parts = []
    if use_labels:
        groups = {}
        for fi, raw_lb in enumerate(prim_labels):
            lb = str(raw_lb).strip() or "unlabeled"
            groups.setdefault(lb, []).append(fi)
        used_safe = set()
        for lb in sorted(groups.keys()):
            safe = _sanitize_part_name(lb, fallback="part")
            base_safe = safe
            suffix = 1
            while safe in used_safe:
                safe = f"{base_safe}_{suffix}"
                suffix += 1
            used_safe.add(safe)
            p_pts, p_faces, orig_v = _extract_compact_submesh(V, F, groups[lb])
            parts.append({
                "name": lb,
                "safe_name": safe,
                "points": p_pts,
                "faces": p_faces,
                "orig_point_indices": orig_v,
                "face_indices": np.asarray(groups[lb], dtype=np.int32),
            })
        return parts

    # Fallback: connected components via vertex-to-face adjacency
    n_f = len(F)
    v_to_faces = [[] for _ in range(len(V))]
    for fi in range(n_f):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        v_to_faces[a].append(fi)
        v_to_faces[b].append(fi)
        v_to_faces[c].append(fi)

    visited = np.zeros(n_f, dtype=bool)
    comp_face_lists = []
    for start_f in range(n_f):
        if visited[start_f]:
            continue
        comp = []
        q = deque([start_f])
        visited[start_f] = True
        while q:
            cf = q.popleft()
            comp.append(cf)
            for vi in (int(F[cf, 0]), int(F[cf, 1]), int(F[cf, 2])):
                for nf in v_to_faces[vi]:
                    if not visited[nf]:
                        visited[nf] = True
                        q.append(nf)
        comp_face_lists.append(comp)

    # Sort largest component first for deterministic part_00, part_01, ... ordering
    comp_face_lists.sort(key=lambda c: (-len(c), min(c)))
    for idx, flist in enumerate(comp_face_lists):
        lb = f"part_{idx:02d}"
        p_pts, p_faces, orig_v = _extract_compact_submesh(V, F, flist)
        parts.append({
            "name": lb,
            "safe_name": lb,
            "points": p_pts,
            "faces": p_faces,
            "orig_point_indices": orig_v,
            "face_indices": np.asarray(flist, dtype=np.int32),
        })
    return parts


def extract_hou_geo_parts(geo, part_attrib="name"):
    """Extract named/component parts from a hou.Geometry object."""
    n_pts = len(geo.points())
    if n_pts == 0:
        return []
    pts = np.frombuffer(
        geo.pointFloatAttribValuesAsString("P"), dtype=np.float32
    ).reshape(n_pts, 3).astype(np.float64)

    attr_name = (part_attrib or "").strip()
    prim_attr = geo.findPrimAttrib(attr_name) if attr_name else None

    tris = []
    labels = [] if prim_attr is not None else None
    for prim in geo.prims():
        if prim.type() != hou.primType.Polygon:
            continue
        verts = prim.vertices()
        if len(verts) < 3:
            continue
        idxs = [v.point().number() for v in verts]
        lb = str(prim.attribValue(prim_attr)) if prim_attr is not None else None
        if len(idxs) == 3:
            tris.append((idxs[0], idxs[1], idxs[2]))
            if labels is not None:
                labels.append(lb)
        else:
            p0 = idxs[0]
            for k in range(1, len(idxs) - 1):
                tris.append((p0, idxs[k], idxs[k + 1]))
                if labels is not None:
                    labels.append(lb)

    if not tris:
        return []
    faces = np.asarray(tris, dtype=np.int32)
    return split_mesh_arrays_into_parts(pts, faces, prim_labels=labels)


def write_mesh_arrays_to_obj(points, faces, path):
    """Write (V, 3) points and (F, 3) triangle faces to a Wavefront OBJ file."""
    pts = np.asarray(points, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int32)
    if len(pts) == 0 or len(F) == 0:
        raise ValueError("Cannot export empty mesh part to OBJ.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = [f"# Exported part by ImplicitMinimalSurfaces HDA (V={len(pts)}, F={len(F)})\n"]
    for x, y, z in pts:
        lines.append(f"v {x:.8g} {y:.8g} {z:.8g}\n")
    for a, b, c in F:
        lines.append(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    return len(pts), len(F)


def _find_part_mapped_file(part_out_dir, stem):
    for ext in (".vtk", ".obj"):
        cand = os.path.join(part_out_dir, f"{stem}_mapped{ext}")
        if os.path.isfile(cand):
            return cand
    return None


def _combine_mesh_list(meshes_with_ids):
    """Concatenate [(part_id, pts, faces), ...] into (pts_all, faces_all, part_id_arr, offsets)."""
    pts_list = []
    faces_list = []
    pid_list = []
    offsets = []
    v_off = 0
    f_off = 0
    for pid, name, pts, faces in meshes_with_ids:
        pts_a = np.asarray(pts, dtype=np.float64)
        faces_a = np.asarray(faces, dtype=np.int32)
        n_v = len(pts_a)
        n_f = len(faces_a)
        pts_list.append(pts_a)
        faces_list.append(faces_a + v_off)
        pid_list.append(np.full(n_v, float(pid), dtype=np.float64))
        offsets.append({
            "part_id": int(pid),
            "name": name,
            "v_start": int(v_off),
            "v_count": int(n_v),
            "f_start": int(f_off),
            "f_count": int(n_f),
        })
        v_off += n_v
        f_off += n_f
    return (
        np.vstack(pts_list),
        np.vstack(faces_list).astype(np.int32),
        np.concatenate(pid_list),
        offsets,
    )


def _write_vtk_helper(path, points, faces, scalars=None):
    """Write VTK PolyData using whichever bundled writer is in scope."""
    if "write_vtk_polydata_standalone" in globals():
        write_vtk_polydata_standalone(path, points, faces, scalars=scalars)
    else:
        write_vtk_polydata(path, points, faces, scalars=scalars)


def combine_pairwise_part_outputs(part_records, out_dir):
    """Combine per-part pairwise outputs into unified mapped meshes, morphs, and metrics.json.

    part_records: list of dicts with keys:
      name, safe_name, out_dir, metrics_json, path_a, path_b, stem_a, stem_b
    """
    os.makedirs(out_dir, exist_ok=True)
    mapped_a_items = []
    mapped_b_items = []
    orig_a_items = []
    orig_b_items = []
    per_part_metrics = []

    for pid, rec in enumerate(part_records):
        pdir = rec["out_dir"]
        ma_path = _find_part_mapped_file(pdir, rec["stem_a"])
        mb_path = _find_part_mapped_file(pdir, rec["stem_b"])
        if ma_path and os.path.isfile(ma_path):
            ma = read_surface_mesh(ma_path)
            mapped_a_items.append((pid, rec["name"], ma["points"], ma["faces"]))
        if mb_path and os.path.isfile(mb_path):
            mb = read_surface_mesh(mb_path)
            mapped_b_items.append((pid, rec["name"], mb["points"], mb["faces"]))
        if os.path.isfile(rec["path_a"]):
            oa = read_surface_mesh(rec["path_a"])
            orig_a_items.append((pid, rec["name"], oa["points"], oa["faces"]))
        if os.path.isfile(rec["path_b"]):
            ob = read_surface_mesh(rec["path_b"])
            orig_b_items.append((pid, rec["name"], ob["points"], ob["faces"]))
        if os.path.isfile(rec["metrics_json"]):
            try:
                with open(rec["metrics_json"], "r", encoding="utf-8") as mf:
                    pm = json.load(mf)
                pm["part_name"] = rec["name"]
                per_part_metrics.append(pm)
            except Exception:
                pass

    part_offsets_a = []
    if mapped_a_items:
        pts_a, faces_a, pid_a, part_offsets_a = _combine_mesh_list(mapped_a_items)
        _write_vtk_helper(
            os.path.join(out_dir, "mesh_a_mapped.vtk"),
            pts_a, faces_a, scalars={"part_id": pid_a},
        )
    if mapped_b_items:
        pts_b, faces_b, pid_b, _ = _combine_mesh_list(mapped_b_items)
        _write_vtk_helper(
            os.path.join(out_dir, "mesh_b_mapped.vtk"),
            pts_b, faces_b, scalars={"part_id": pid_b},
        )

    comb_in_dir = os.path.join(out_dir, "combined_inputs")
    os.makedirs(comb_in_dir, exist_ok=True)
    comb_a_path = os.path.join(comb_in_dir, "mesh_a.obj")
    comb_b_path = os.path.join(comb_in_dir, "mesh_b.obj")
    if orig_a_items:
        pa, fa, _, _ = _combine_mesh_list(orig_a_items)
        write_mesh_arrays_to_obj(pa, fa, comb_a_path)
    if orig_b_items:
        pb, fb, _, _ = _combine_mesh_list(orig_b_items)
        write_mesh_arrays_to_obj(pb, fb, comb_b_path)

    # Combine morph frames if every part produced them
    morph_frame_lists = []
    for rec in part_records:
        mdir = os.path.join(rec["out_dir"], "morph")
        if os.path.isdir(mdir):
            fnames = sorted(fn for fn in os.listdir(mdir) if fn.lower().endswith(".vtk"))
            morph_frame_lists.append((rec["name"], mdir, fnames))
        else:
            morph_frame_lists.append((rec["name"], mdir, []))

    n_frames = min((len(fl[2]) for fl in morph_frame_lists), default=0)
    if n_frames > 0:
        out_morph_dir = os.path.join(out_dir, "morph")
        os.makedirs(out_morph_dir, exist_ok=True)
        for fi in range(n_frames):
            frame_items = []
            for pid, (pname, mdir, fnames) in enumerate(morph_frame_lists):
                fm = read_surface_mesh(os.path.join(mdir, fnames[fi]))
                frame_items.append((pid, pname, fm["points"], fm["faces"]))
            fpts, ffaces, fpid, _ = _combine_mesh_list(frame_items)
            _write_vtk_helper(
                os.path.join(out_morph_dir, f"morph_{fi:03d}.vtk"),
                fpts, ffaces, scalars={"part_id": fpid},
            )

    # Roll up metrics and QA verdicts across all parts
    qa_failures = []
    qa_warnings = []
    tot_va = tot_vb = tot_fa = tot_fb = tot_inva = tot_invb = 0
    sd_num = sd_den = 0.0
    for pm in per_part_metrics:
        pname = pm.get("part_name", "part")
        va = int(pm.get("nVerticesA", 0))
        vb = int(pm.get("nVerticesB", 0))
        fa = int(pm.get("nFacesA", 0))
        fb = int(pm.get("nFacesB", 0))
        tot_va += va
        tot_vb += vb
        tot_fa += fa
        tot_fb += fb
        tot_inva += int(pm.get("invertedFacesA", 0))
        tot_invb += int(pm.get("invertedFacesB", 0))
        if "symDirichletAvg" in pm and (va + vb) > 0:
            sd_num += float(pm["symDirichletAvg"]) * float(va + vb)
            sd_den += float(va + vb)
        qa = pm.get("qa", {})
        for msg in qa.get("failures", []):
            qa_failures.append(f"[{pname}] {msg}")
        for msg in qa.get("warnings", []):
            qa_warnings.append(f"[{pname}] {msg}")

    qa_status = "FAIL" if qa_failures else ("WARN" if qa_warnings else "PASS")
    combined_metrics = {
        "multiPart": True,
        "nParts": len(part_records),
        "nVerticesA": tot_va,
        "nVerticesB": tot_vb,
        "nFacesA": tot_fa,
        "nFacesB": tot_fb,
        "invertedFacesA": tot_inva,
        "invertedFacesB": tot_invb,
        "symDirichletAvg": (sd_num / sd_den) if sd_den > 0 else 0.0,
        "qa": {
            "status": qa_status,
            "failures": qa_failures,
            "warnings": qa_warnings,
        },
        "parts": per_part_metrics,
    }
    metrics_json = os.path.join(out_dir, "metrics.json")
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(combined_metrics, f, indent=2)

    meta = {
        "mode": "pairwise",
        "multi_part": True,
        "exported_morph_mode": part_records[0].get("exported_morph_mode"),
        "stem_a": "mesh_a",
        "stem_b": "mesh_b",
        "path_a": comb_a_path,
        "path_b": comb_b_path,
        "out_dir": out_dir,
        "metrics_json": metrics_json,
        "parts": part_offsets_a,
    }
    with open(os.path.join(out_dir, ".ims_run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return combined_metrics


# ---------------------------------------------------------------------------
# Joint Multi-Part Atlas / SSM Builder (Shared GPA + Joint PCA)
# ---------------------------------------------------------------------------

def _mp_umeyama_align(src, dst, allow_scale=True):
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


def _mp_run_shared_gpa(X_raw, allow_scale=True, max_iters=15, tol=1e-6):
    N, V, _ = X_raw.shape
    X = X_raw.astype(np.float64).copy()
    ref_centroid = np.mean(X[0], axis=0)
    ref = X[0] - ref_centroid
    ref_scale = float(np.sqrt(np.mean(np.sum(ref * ref, axis=1))))
    if ref_scale < 1e-12:
        ref_scale = 1.0

    transforms = [None] * N
    for _ in range(max_iters):
        X_next = np.empty_like(X)
        for i in range(N):
            al, sc, R, t = _mp_umeyama_align(X_raw[i], ref, allow_scale=allow_scale)
            X_next[i] = al
            transforms[i] = {
                "scale": float(sc),
                "rotation": R.reshape(-1).tolist(),
                "translation": t.tolist(),
            }
        new_ref = np.mean(X_next, axis=0)
        new_ref -= np.mean(new_ref, axis=0)
        if allow_scale:
            cur_scale = float(np.sqrt(np.mean(np.sum(new_ref * new_ref, axis=1))))
            if cur_scale > 1e-12:
                new_ref *= ref_scale / cur_scale
        delta = float(np.linalg.norm(new_ref - ref)) / max(float(np.linalg.norm(ref)), 1e-12)
        X = X_next
        ref = new_ref
        if delta < tol:
            break

    mean_pts = np.mean(X, axis=0)
    return X, mean_pts, transforms, ref_scale


def _mp_invert_procrustes(pts, tf):
    if not tf:
        return pts
    scale = float(tf.get("scale", 1.0))
    if abs(scale) < 1e-12:
        scale = 1.0
    R = np.asarray(tf.get("rotation", [1, 0, 0, 0, 1, 0, 0, 0, 1]), dtype=np.float64).reshape(3, 3)
    t = np.asarray(tf.get("translation", [0, 0, 0]), dtype=np.float64).reshape(1, 3)
    return ((pts - t) @ R) / scale


def _mp_load_part_atlas(part_name, part_dir, invert_procrustes=True):
    bundle = load_atlas_bundle_from_disk(part_dir)
    meshes, qa_entries = {}, {}
    for entry, pts in zip(bundle["entries"], bundle["X_all"]):
        name = entry["name"]
        transform = entry["report"].get("procrustesTransform")
        if invert_procrustes and transform:
            pts = _mp_invert_procrustes(pts, transform)
        meshes[name] = pts
        qa_entries[name] = entry["report"]["qa"]
    return {"name": part_name, "dir": part_dir, "faces": bundle["tmpl"]["faces"],
            "meshes": meshes, "qa_entries": qa_entries}


def _mp_write_ssm_modes_bin(
    path, mean_pts, pw_var, pw_rms, Vt, eigvals, var_ratio, cum_var, scores,
    subject_names, shape_space=True, ref_scale=1.0,
):
    N = len(subject_names)
    V = mean_pts.shape[0]
    K = Vt.shape[0]
    with open(path, "wb") as f:
        f.write(b"IMSSSM01")
        f.write(struct.pack("<IIII", 1, N, V, K))
        f.write(struct.pack("<Id", 1 if shape_space else 0, float(ref_scale)))
        f.write(np.ascontiguousarray(mean_pts, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(pw_var, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(pw_rms, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(Vt, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(eigvals, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(var_ratio, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(cum_var, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(scores, dtype="<f8").tobytes())
        for sname in subject_names:
            b = sname.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def build_joint_multipart_atlas(
    part_specs,
    out_dir,
    space="shape",
    invert_procrustes=True,
    export_modes=5,
    export_sd=2.0,
):
    """Build a joint Multi-Part Atlas & SSM from [(part_name, part_dir), ...].

    Writes standard atlas_template.vtk, ssm_modes.bin, subjects/*_resampled.vtk,
    atlas_report.json, joint_ssm_model.json, and pca_modes/*.vtk into out_dir.
    """
    if len(part_specs) < 1:
        raise ValueError("build_joint_multipart_atlas requires at least 1 part.")

    parts = [
        _mp_load_part_atlas(name, pdir, invert_procrustes=invert_procrustes)
        for name, pdir in part_specs
    ]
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
    f_offset = 0
    for pidx, p in enumerate(parts):
        v_count = p["meshes"][shared[0]].shape[0]
        f_count = p["faces"].shape[0]
        part_offsets.append({
            "part_id": pidx,
            "name": p["name"],
            "v_start": v_offset,
            "v_count": v_count,
            "f_start": f_offset,
            "f_count": f_count,
        })
        combined_faces.append(p["faces"] + v_offset)
        part_ids.append(np.full(v_count, float(pidx), dtype=np.float64))
        v_offset += v_count
        f_offset += f_count

    faces_all = np.vstack(combined_faces).astype(np.int32)
    part_id_arr = np.concatenate(part_ids)
    V_total = int(v_offset)
    N = len(shared)

    X_raw = np.empty((N, V_total, 3), dtype=np.float64)
    for i, sname in enumerate(shared):
        X_raw[i] = np.vstack([p["meshes"][sname] for p in parts])

    allow_scale = (space == "shape")
    X_aligned, mean_pts, gpa_transforms, ref_scale = _mp_run_shared_gpa(
        X_raw, allow_scale=allow_scale
    )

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
    scores = D @ Vt.T

    disp_sq = np.sum((X_aligned - mean_pts[None, :, :]) ** 2, axis=2)
    pw_var = np.sum(disp_sq, axis=0) / max(N - 1, 1)
    pw_rms = np.sqrt(np.mean(disp_sq, axis=0))

    os.makedirs(out_dir, exist_ok=True)
    subj_out_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_out_dir, exist_ok=True)
    modes_dir = os.path.join(out_dir, "pca_modes")
    os.makedirs(modes_dir, exist_ok=True)

    mean_scalars = {"part_id": part_id_arr, "rms_displacement_mm": pw_rms}
    _write_vtk_helper(os.path.join(out_dir, "joint_mean.vtk"), mean_pts, faces_all, scalars=mean_scalars)
    _write_vtk_helper(os.path.join(out_dir, "atlas_template.vtk"), mean_pts, faces_all, scalars=mean_scalars)

    for i, sname in enumerate(shared):
        svtk = os.path.join(subj_out_dir, f"{sname}_resampled.vtk")
        _write_vtk_helper(svtk, X_aligned[i], faces_all, scalars={"part_id": part_id_arr})

    _mp_write_ssm_modes_bin(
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
            _write_vtk_helper(
                mvtk, pts_k, faces_all, scalars={"part_id": part_id_arr, "mode_displacement_mm": disp_k}
            )

    model_json = {
        "multiPart": True,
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

    # Roll up per-subject QA across all parts
    subj_reports = []
    any_fail = False
    any_warn = False
    for i, sname in enumerate(shared):
        s_fails = []
        s_warns = []
        for p in parts:
            pqa = p["qa_entries"].get(sname, {})
            for msg in pqa.get("failures", []):
                s_fails.append(f"[{p['name']}] {msg}")
            for msg in pqa.get("warnings", []):
                s_warns.append(f"[{p['name']}] {msg}")
        if s_fails:
            s_status = "FAIL"
            any_fail = True
        elif s_warns:
            s_status = "WARN"
            any_warn = True
        else:
            s_status = "PASS"
        subj_reports.append({
            "name": sname,
            "procrustesTransform": gpa_transforms[i],
            "qa": {"status": s_status, "failures": s_fails, "warnings": s_warns},
        })

    atlas_report = {
        "multiPart": True,
        "partsChecked": True,
        "jointGate": 2,
        "parts": part_offsets,
        "qa": {"status": "FAIL" if any_fail else ("WARN" if any_warn else "PASS")},
        "subjects": subj_reports,
    }
    with open(os.path.join(out_dir, "atlas_report.json"), "w", encoding="utf-8") as f:
        json.dump(atlas_report, f, indent=2)

    scores_csv = os.path.join(out_dir, "pc_scores.csv")
    with open(scores_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject"] + [f"PC{k + 1}" for k in range(K_max)])
        for i, sname in enumerate(shared):
            w.writerow([sname] + [f"{float(scores[i, k]):.6f}" for k in range(K_max)])

    return model_json


def stamp_multipart_prim_groups(geo, parts_meta):
    """Stamp primitive 'part' string attribute and per-part primitive groups on a hou.Geometry."""
    if hou is None or not parts_meta:
        return
    prims = geo.prims()
    n_prims = len(prims)
    if n_prims == 0:
        return
    if geo.findPrimAttrib("part") is None:
        geo.addAttrib(hou.attribType.Prim, "part", "")
    for pinfo in parts_meta:
        pname = str(pinfo.get("name", "part"))
        f_start = int(pinfo.get("f_start", 0))
        f_count = int(pinfo.get("f_count", 0))
        if f_count <= 0 or f_start >= n_prims:
            continue
        f_end = min(n_prims, f_start + f_count)
        grp_name = _sanitize_part_name(pname, fallback="part")
        grp = geo.findPrimGroup(grp_name) or geo.createPrimGroup(grp_name)
        for fi in range(f_start, f_end):
            pr = prims[fi]
            pr.setAttribValue("part", pname)
            grp.add(pr)
