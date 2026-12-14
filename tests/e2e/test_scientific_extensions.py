#!/usr/bin/env python3
"""End-to-end headless verification of all Tier 1 & Tier 2 scientific extensions."""

import csv
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HDA_SRC = os.path.join(REPO_ROOT, "houdini_hda", "src")
if HDA_SRC not in sys.path:
    sys.path.insert(0, HDA_SRC)

import ims_stats_core as core  # noqa: E402
import ims_topology as topo  # noqa: E402

CLI_STATS = os.path.join(REPO_ROOT, "scripts", "ims_stats_cli.py")
CLI_MULTI = os.path.join(REPO_ROOT, "scripts", "ims_multi_object_ssm.py")


def _make_icosphere(radius=10.0, subdivisions=2):
    """Build a closed outward-oriented genus-0 triangulated sphere."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    verts = np.asarray(verts, dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    verts = verts.tolist()

    for _ in range(subdivisions):
        mid_cache = {}
        new_faces = []

        def _mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (np.asarray(verts[a]) + np.asarray(verts[b]))
            m /= np.linalg.norm(m)
            idx = len(verts)
            verts.append(m.tolist())
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = _mid(a, b)
            bc = _mid(b, c)
            ca = _mid(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces

    V = np.asarray(verts, dtype=np.float64) * radius
    F = np.asarray(faces, dtype=np.int32)
    centers = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
    normals = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.mean(np.sum(centers * normals, axis=1)) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def _write_synthetic_atlas(atlas_dir, names, X_all, faces, transforms=None):
    """Write a complete canonical disk Atlas bundle."""
    os.makedirs(os.path.join(atlas_dir, "subjects"), exist_ok=True)
    N, V, _ = X_all.shape
    mean_pts = np.mean(X_all, axis=0)
    core.write_vtk_polydata_standalone(os.path.join(atlas_dir, "atlas_template.vtk"), mean_pts, faces)
    for i, sname in enumerate(names):
        core.write_vtk_polydata_standalone(
            os.path.join(atlas_dir, "subjects", f"{sname}_resampled.vtk"),
            X_all[i],
            faces,
        )
    D = (X_all - mean_pts[None, :, :]).reshape(N, 3 * V)
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    K = min(N - 1, len(S))
    Vt = Vt[:K]
    eigvals = (S[:K] ** 2) / max(N - 1, 1)
    tot = max(float(np.sum(eigvals)), 1e-18)
    explained = eigvals / tot
    cumulative = np.cumsum(explained)
    pc_scores = D @ Vt.T  # (N, K)
    disp_sq = np.sum((X_all - mean_pts[None, :, :]) ** 2, axis=2)
    pw_var = np.sum(disp_sq, axis=0) / max(N - 1, 1)
    pw_rms = np.sqrt(np.mean(disp_sq, axis=0))

    with open(os.path.join(atlas_dir, "ssm_modes.bin"), "wb") as f:
        f.write(b"SSM1")
        f.write(struct.pack("<III", V, N, K))
        f.write(struct.pack("<B", 1))
        f.write(struct.pack("<d", 1.0))
        for sname in names:
            b = sname.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(mean_pts.astype("<f8").reshape(V, 3).tobytes())
        f.write(pw_var.astype("<f8").reshape(V).tobytes())
        f.write(pw_rms.astype("<f8").reshape(V).tobytes())
        if K > 0:
            f.write(Vt.astype("<f8").reshape(K, V, 3).tobytes())
            f.write(eigvals.astype("<f8").reshape(K).tobytes())
            f.write(explained.astype("<f8").reshape(K).tobytes())
            f.write(cumulative.astype("<f8").reshape(K).tobytes())
            f.write(pc_scores.astype("<f8").reshape(N, K).T.copy().tobytes())

    subj_recs = []
    for i, sname in enumerate(names):
        tf = transforms[i] if transforms is not None else {
            "scale": 1.0,
            "rotation": np.eye(3).reshape(-1).tolist(),
            "translation": [0.0, 0.0, 0.0],
        }
        # Synthetic shapes are generated directly in correspondence.
        subj_recs.append({
            "name": sname, "procrustesTransform": tf, "outerIter": 1,
            "initialization": "synthetic", "slicesTotal": V, "slicesUnique": V,
            "missing": 0, "invertedFaces": 0, "totalFaces": len(faces),
            "reverseSlices": V, "reverseUnique": V, "reverseMissing": 0,
            "reverseInversions": 0, "reverseFaces": len(faces),
            "cappedMissingA": 0, "cappedMissingB": 0, "phiExact": True,
            "optimizerStages": [{"stage": "dense", "epsilon": 1.0, "ret": 0,
                                 "reason": "converged", "iterations": 1}],
            "qa": {"status": "PASS", "failures": [], "warnings": []},
        })
    report = {"subjects": subj_recs, "initializationHistory": subj_recs, "shapeSpace": True,
              "registrationGate": 2, "completedOuterIterations": 1, "diagnosticOnly": False,
              "templateVertices": V, "initialTemplateIndex": -1, "genus": 0, "nSubjects": N}
    with open(os.path.join(atlas_dir, "atlas_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(atlas_dir, "atlas_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(core.atlas_manifest(atlas_dir, report), f, indent=2)


def test_curvature_and_thickness():
    print("[1/6] Testing cotangent curvature & Möller-Trumbore ray-cast wall thickness...")
    R = 10.0
    V, F = _make_icosphere(radius=R, subdivisions=2)
    curv = core.compute_surface_curvature(V, F)
    H = curv["mean_curvature"]
    K = curv["gaussian_curvature"]
    med_H = float(np.median(np.abs(H)))
    med_K = float(np.median(K))
    assert abs(med_H - 1.0 / R) < 0.015, f"Expected |H|~{1.0/R:.4f}, got {med_H:.4f}"
    assert abs(med_K - 1.0 / (R * R)) < 0.0025, f"Expected K~{1.0/(R*R):.5f}, got {med_K:.5f}"

    thick = core.compute_raycast_wall_thickness(V, F)
    med_t = float(np.median(thick))
    assert abs(med_t - 2.0 * R) < 0.6, f"Expected thickness ~{2*R:.2f} mm, got {med_t:.2f} mm"
    print(f"      PASS: |H|={med_H:.4f} (true {1/R:.4f}), K={med_K:.5f} (true {1/(R*R):.5f}), thickness={med_t:.2f} mm (true {2*R:.1f})")


def test_topology_precleaning():
    print("[2/6] Testing automated small-defect topological pre-cleaning...")
    V, F = _make_icosphere(radius=10.0, subdivisions=2)
    F_hole = F[1:].copy()
    isl_v = np.array([[50.0, 0.0, 0.0], [51.0, 0.0, 0.0], [50.0, 1.0, 0.0], [50.0, 0.0, 1.0]])
    n0 = V.shape[0]
    isl_f = np.array([[n0, n0 + 2, n0 + 1], [n0, n0 + 1, n0 + 3], [n0, n0 + 3, n0 + 2], [n0 + 1, n0 + 2, n0 + 3]], dtype=np.int32)
    V_dirty = np.vstack([V, isl_v])
    F_dirty = np.vstack([F_hole, isl_f])

    audit = topo.clean_mesh_small_defects_np(
        V_dirty, F_dirty, drop_islands=True, max_hole_diam=15.0
    )
    assert audit["before"]["components"] == 2, audit
    assert audit["before"]["boundary_loops"] == 1, audit
    assert audit["after"]["components"] == 1, audit
    assert audit["after"]["boundary_loops"] == 0, audit
    assert audit["after"]["genus"] == 0, audit
    assert audit["holes_capped"] == 1, audit
    assert audit["islands_removed"] == 1, audit
    print(f"      PASS: comp {audit['before']['components']}->{audit['after']['components']}, "
          f"b {audit['before']['boundary_loops']}->{audit['after']['boundary_loops']}, "
          f"g={audit['after']['genus']}")


def test_mancova_longitudinal_scalars_classifier_and_triad(tmp_dir):
    print("[3/6] Testing MANCOVA, Longitudinal Group*Time, Validation Triad, Scalar Stats & Classifier...")
    rng = np.random.default_rng(1234)
    V_base, F_base = _make_icosphere(radius=10.0, subdivisions=2)
    unit_n = V_base / np.linalg.norm(V_base, axis=1, keepdims=True)
    V_cnt = V_base.shape[0]

    cap_z = np.clip(unit_n[:, 2], 0.0, 1.0) ** 2
    cap_x = np.clip(unit_n[:, 0], 0.0, 1.0) ** 2

    names = []
    X_list = []
    rows = []
    transforms = []
    idx = 0
    for s_idx in range(12):
        grp = "Control" if s_idx < 6 else "Patient"
        sid = f"P{s_idx + 1:02d}"
        age = 30.0 + 4.0 * s_idx + float(rng.normal(0.0, 1.0))
        subj_re = rng.normal(0.0, 0.15, size=(V_cnt, 3))
        for t_val in (0.0, 1.0):
            sname = f"{grp}_{sid}_T{int(t_val)}"
            names.append(sname)
            disp = np.zeros((V_cnt, 3), dtype=np.float64)
            if grp == "Patient":
                disp += (1.8 * cap_z)[:, None] * unit_n
                disp += (2.2 * t_val * cap_z)[:, None] * unit_n
            disp += (0.08 * (age - 50.0) * cap_x)[:, None] * unit_n
            disp += subj_re + rng.normal(0.0, 0.12, size=(V_cnt, 3))
            X_list.append(V_base + disp)
            sc = 1.0 + 0.05 * (1.0 if grp == "Patient" else 0.0) + float(rng.normal(0.0, 0.01))
            transforms.append({
                "scale": sc,
                "rotation": np.eye(3).reshape(-1).tolist(),
                "translation": [0.0, 0.0, 0.0],
            })
            rows.append({
                "idx": idx,
                "name": sname,
                "factor_a": grp,
                "factor_b": f"T{int(t_val)}",
                "subject_id": sid,
                "include": True,
                "covariates": {"Age": age, "Time": t_val},
            })
            idx += 1

    X_all = np.asarray(X_list, dtype=np.float64)
    atlas_dir = os.path.join(tmp_dir, "atlas_main")
    _write_synthetic_atlas(atlas_dir, names, X_all, F_base, transforms=transforms)

    csv_path = os.path.join(tmp_dir, "design.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "Group", "Visit", "subject_id", "Age", "Time", "include"])
        for r in rows:
            w.writerow([
                r["name"], r["factor_a"], r["factor_b"], r["subject_id"],
                f"{r['covariates']['Age']:.3f}", f"{r['covariates']['Time']:.1f}", 1,
            ])

    bundle = core.load_atlas_bundle_from_disk(atlas_dir)
    inc_indices = [r["idx"] for r in rows]
    log_cs, raw_cs, cs_src = core.extract_log_centroid_sizes_standalone(bundle["entries"], inc_indices, bundle["X_all"])
    cov_dict = {
        "Age": np.asarray([r["covariates"]["Age"] for r in rows], dtype=np.float64),
        "Time": np.asarray([r["covariates"]["Time"] for r in rows], dtype=np.float64),
    }

    # (a) MANCOVA with Age + log(CentroidSize) + Longitudinal Group*Time
    res = core.run_group_stats_core(
        bundle["X_all"],
        bundle["tmpl"]["points"],
        bundle["tmpl"]["faces"],
        bundle["ssm"],
        rows,
        atlas_dir=atlas_dir,
        design_mode="one_way",
        factor_a_name="Group",
        k_modes=5,
        n_perms=199,
        alpha=0.05,
        seed=42,
        covariates=cov_dict,
        include_allometry=True,
        longitudinal_cov="Time",
        log_cs=log_cs,
        raw_cs=raw_cs,
        cs_src=cs_src,
    )
    terms = res["proc_anova"]["terms"]
    assert "factor_a" in terms and terms["factor_a"]["p_perm"] < 0.05, terms.get("factor_a")
    assert "cov:Age" in terms and terms["cov:Age"]["p_perm"] < 0.05, terms.get("cov:Age")
    assert "long:Time" in terms and terms["long:Time"]["p_perm"] < 0.05, terms.get("long:Time")
    assert "cov:log(CentroidSize)" in terms, list(terms.keys())

    # Verify Age 3D partial regression slope recovers planted +X pole pattern
    age_slope = core.compute_covariate_slope_3d(
        bundle["X_all"], bundle["tmpl"]["points"], bundle["tmpl"]["faces"],
        [r["factor_a"] for r in rows], None, False, cov_dict, "Age", alpha=0.05,
    )
    corr = float(np.corrcoef(age_slope["signed_slope_mm"], cap_x)[0, 1])
    assert corr > 0.85, f"Expected Age slope correlation > 0.85, got {corr:.3f}"

    # Verify subject-aware LOSO-CV LDA + classifier artifact
    assert res["lda"]["valid"] and res["lda"]["cv_scheme"] == "LOSO-CV"
    assert res["lda"]["loo_acc"] >= 0.85, res["lda"]
    export_dir = os.path.join(atlas_dir, "group_stats_export")
    written = core.export_group_stats_bundle(res, export_dir)
    clf_path = written["classifier_json"]
    assert clf_path and os.path.isfile(clf_path)

    # (b) Out-of-sample scoring against saved classifier
    clf = core.load_group_classifier(clf_path)
    ssm = bundle["ssm"]
    new_patient = V_base + (3.5 * cap_z)[:, None] * unit_n
    pc_new = ssm["modes"].reshape(ssm["nModes"], -1) @ (new_patient - ssm["meanShape"]).reshape(-1)
    scored = core.score_projected_subject(pc_new, clf, model_identity=ssm["modelIdentity"])
    assert scored["predicted_class"] == "Patient", scored
    assert scored["posterior"]["Patient"] > 0.7, scored
    # Same vector length, different fitted basis. Never infer identity from rank.
    wrong_model = dict(ssm["modelIdentity"], sha256="0" * 64)
    for vector, identity in [(pc_new, wrong_model), (pc_new, None),
                             (pc_new[:-1], ssm["modelIdentity"]),
                             (np.full_like(pc_new, np.nan), ssm["modelIdentity"])]:
        try:
            core.score_projected_subject(vector, clf, model_identity=identity)
        except ValueError:
            continue
        raise AssertionError("Classifier accepted invalid scores or fitted model")

    # (c) 3-Metric SSM Validation Triad (with LOSO subject_ids)
    sids = [r["subject_id"] for r in rows]
    triad = core.compute_ssm_validation_triad(bundle["X_all"], subject_ids=sids, n_specificity_samples=80, seed=42)
    assert triad["cv_scheme"] == "LOSO"
    comp = triad["compactness"]
    assert all(comp[i] <= comp[i + 1] + 1e-9 for i in range(len(comp) - 1)), "Compactness must be monotonic"
    assert triad["generalization_mean_mm"][-1] < triad["generalization_mean_mm"][0]
    triad_csv = os.path.join(atlas_dir, "ssm_validation_triad.csv")
    core.export_ssm_validation_csv(triad, triad_csv)
    assert os.path.isfile(triad_csv)

    # (d) Scalar-field Group Stats (wall_thickness_mm)
    res_sc = core.run_group_stats_core(
        bundle["X_all"],
        bundle["tmpl"]["points"],
        bundle["tmpl"]["faces"],
        bundle["ssm"],
        rows,
        atlas_dir=atlas_dir,
        design_mode="one_way",
        factor_a_name="Group",
        k_modes=4,
        n_perms=199,
        alpha=0.05,
        seed=42,
        target_field="wall_thickness_mm",
    )
    sf = res_sc["scalar_stats"]
    assert sf is not None and sf["field_name"] == "wall_thickness_mm"
    assert sf["n_sig_fdr"] > 0, sf

    print(
        f"      PASS: Group p={terms['factor_a']['p_perm']:.4f}, Age p={terms['cov:Age']['p_perm']:.4f} (slope r={corr:.3f}), "
        f"Group*Time p={terms['long:Time']['p_perm']:.4f}, LOSO Acc={100*res['lda']['loo_acc']:.1f}%, "
        f"NewPatient->'{scored['predicted_class']}' ({100*scored['posterior']['Patient']:.1f}%), "
        f"WallThick FDR hits={sf['n_sig_fdr']}/{V_cnt}"
    )
    return atlas_dir, csv_path, clf_path


def test_cli_subcommands(atlas_dir, csv_path, clf_path, tmp_dir):
    print("[4/6] Testing standalone CLI (ims_stats_cli.py) all 4 subcommands...")
    r1 = subprocess.run(
        [
            sys.executable, CLI_STATS, "group-stats",
            "--atlas-dir", atlas_dir,
            "--csv", csv_path,
            "--factor-a-name", "Group",
            "--covariate", "Age", "--covariate", "Time",
            "--primary-covariate", "Time",
            "--allometry", "--longitudinal",
            "--n-perms", "99",
            "--out", os.path.join(tmp_dir, "cli_gs_out"),
        ],
        capture_output=True, text=True, check=True,
    )
    assert "Group x Time" in r1.stdout, r1.stdout

    subprocess.run(
        [
            sys.executable, CLI_STATS, "validate-ssm",
            "--atlas-dir", atlas_dir,
            "--csv", csv_path,
            "--samples", "60",
            "--out", os.path.join(tmp_dir, "cli_triad.csv"),
        ],
        capture_output=True, text=True, check=True,
    )
    assert os.path.isfile(os.path.join(tmp_dir, "cli_triad.csv"))

    subprocess.run(
        [
            sys.executable, CLI_STATS, "surface-scalars",
            "--atlas-dir", atlas_dir,
            "--fields", "wall_thickness_mm", "mean_curvature",
            "--out", os.path.join(tmp_dir, "cli_scalars"),
        ],
        capture_output=True, text=True, check=True,
    )
    assert os.path.isfile(os.path.join(tmp_dir, "cli_scalars", "cohort_surface_scalars_summary.csv"))

    sample_vtk = os.path.join(atlas_dir, "subjects", "Patient_P07_T1_resampled.vtk")
    subprocess.run(
        [
            sys.executable, CLI_STATS, "classify-subject",
            "--classifier", clf_path,
            "--subject", sample_vtk,
            "--atlas-dir", atlas_dir,
            "--out", os.path.join(tmp_dir, "cli_classified.json"),
        ],
        capture_output=True, text=True, check=True,
    )
    with open(os.path.join(tmp_dir, "cli_classified.json"), "r", encoding="utf-8") as f:
        cl_out = json.load(f)
    assert cl_out["predicted_class"] == "Patient", cl_out
    print("      PASS: All 4 ims_stats_cli.py subcommands succeeded.")


def test_multi_object_ssm(tmp_dir):
    print("[5/6] Testing Multi-Object Joint SSM (ims_multi_object_ssm.py)...")
    rng = np.random.default_rng(77)
    V_sph, F_sph = _make_icosphere(radius=5.0, subdivisions=1)
    N = 10
    names = [f"Subj_{i:02d}" for i in range(N)]

    X_a_local = []
    X_b_local = []
    tf_a = []
    tf_b = []
    design_rows = []
    for i in range(N):
        grp = "Tight" if i < 5 else "Wide"
        gap = 0.0 if grp == "Tight" else 6.0
        gap += float(rng.normal(0.0, 0.3))
        world_a = V_sph + np.array([-10.0, 0.0, 0.0]) + rng.normal(0.0, 0.05, size=V_sph.shape)
        world_b = V_sph + np.array([10.0 + gap, 0.0, 0.0]) + rng.normal(0.0, 0.05, size=V_sph.shape)
        ta = -np.mean(world_a, axis=0)
        tb = -np.mean(world_b, axis=0)
        X_a_local.append(world_a + ta)
        X_b_local.append(world_b + tb)
        tf_a.append({"scale": 1.0, "rotation": np.eye(3).reshape(-1).tolist(), "translation": ta.tolist()})
        tf_b.append({"scale": 1.0, "rotation": np.eye(3).reshape(-1).tolist(), "translation": tb.tolist()})
        design_rows.append((names[i], grp))

    part_a_dir = os.path.join(tmp_dir, "part_a")
    part_b_dir = os.path.join(tmp_dir, "part_b")
    _write_synthetic_atlas(part_a_dir, names, np.asarray(X_a_local), F_sph, transforms=tf_a)
    _write_synthetic_atlas(part_b_dir, names, np.asarray(X_b_local), F_sph, transforms=tf_b)

    mo_csv = os.path.join(tmp_dir, "mo_design.csv")
    with open(mo_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject", "factor_a"])
        for s, g in design_rows:
            w.writerow([s, g])

    joint_dir = os.path.join(tmp_dir, "joint_ssm")
    subprocess.run(
        [
            sys.executable, CLI_MULTI,
            "--part", f"organA:{part_a_dir}",
            "--part", f"organB:{part_b_dir}",
            "--out", joint_dir,
            "--space", "form",
            "--csv", mo_csv,
            "--n-perms", "199",
        ],
        capture_output=True, text=True, check=True,
    )
    with open(os.path.join(joint_dir, "joint_ssm_model.json"), "r", encoding="utf-8") as f:
        jm = json.load(f)
    assert jm["n_vertices"] == 2 * V_sph.shape[0]
    assert jm["explained_variance_ratio"][0] > 0.85, jm["explained_variance_ratio"]
    assert os.path.isfile(os.path.join(joint_dir, "group_stats_export", "group_classifier.json"))
    print(f"      PASS: Joint SSM V={jm['n_vertices']}, Joint PC1={100*jm['explained_variance_ratio'][0]:.1f}% (captures relative pose coupling)")


def main():
    with tempfile.TemporaryDirectory(prefix="ims_sci_e2e_") as tmp_dir:
        test_curvature_and_thickness()
        test_topology_precleaning()
        atlas_dir, csv_path, clf_path = test_mancova_longitudinal_scalars_classifier_and_triad(tmp_dir)
        test_cli_subcommands(atlas_dir, csv_path, clf_path, tmp_dir)
        test_multi_object_ssm(tmp_dir)
    print("[6/6] ALL HEADLESS SCIENTIFIC EXTENSION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
