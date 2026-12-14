#!/usr/bin/env python3
"""Headless CLI for Implicit Minimal Surfaces scientific statistics & SSM validation.

Zero Houdini dependency — imports ``ims_stats_core`` directly so researchers can
run reproducible batch analyses on clusters, CI pipelines, or laptops.

Subcommands:
    group-stats       Run RRPP Procrustes ANOVA / MANCOVA / Longitudinal / LDA / Vertex FDR
                      (and optional surface scalar-field stats) from an Atlas folder + CSV.
    validate-ssm      Compute the 3-metric SSM Validation Triad (Compactness, Generalization,
                      Specificity) and export ssm_validation_triad.csv.
    surface-scalars   Compute per-subject & cohort-mean cotangent curvature (H, K) and
                      ray-cast wall thickness (mm), exporting VTKs and summary CSV.
    classify-subject  Score a projection JSON or an atlas training VTK against a saved
                      group_classifier.json (LDA score, posterior, Mahalanobis percentile).
"""

import argparse
import importlib.util
import csv
import json
import os
import sys

import numpy as np

# Allow importing ims_stats_core directly from sibling houdini_hda/src
# Resolve exactly the statistics implementation shipped with this checkout.
# An unrelated parent module or sys.modules cache must never decide eligibility.
_CORE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
                          "houdini_hda", "src", "ims_stats_core.py")
_spec = importlib.util.spec_from_file_location("_ims_local_stats_core", _CORE_PATH)
if _spec is None or _spec.loader is None or not os.path.isfile(_CORE_PATH):
    raise ImportError(f"Missing checkout statistics module: {_CORE_PATH}")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


def _cmd_group_stats(args):
    bundle = core.load_atlas_bundle_from_disk(args.atlas_dir)
    covariates = [name.strip() for name in args.covariate]
    if args.primary_covariate and not args.longitudinal:
        raise ValueError("--primary-covariate requires --longitudinal.")
    raw_rows = core.load_design_rows_from_csv_core(
        args.csv,
        factor_a_name=args.factor_a_name,
        factor_b_name=args.factor_b_name,
        covariate_names=covariates or None,
    )
    rows_inc, X_inc, inc_indices, cov_dict = core.select_group_scans(
        bundle, raw_rows, covariate_names=covariates or None
    )
    log_cs, raw_cs, cs_src = core.extract_log_centroid_sizes_standalone(
        bundle["entries"], inc_indices, X_inc
    )

    long_cov = (args.primary_covariate.strip() or "Time") if args.longitudinal else None
    if long_cov and long_cov not in cov_dict:
        raise ValueError(f"Longitudinal analysis requires covariate {long_cov!r} for each included scan.")

    result = core.run_group_stats_core(
        X_inc,
        bundle["ssm"]["meanShape"],
        bundle["tmpl"]["faces"],
        bundle["ssm"],
        rows_inc,
        atlas_dir=bundle["atlas_dir"],
        n_total=len(bundle["entries"]),
        design_mode=args.design,
        factor_a_name=args.factor_a_name,
        factor_b_name=args.factor_b_name,
        k_modes=args.k_modes,
        n_perms=args.n_perms,
        alpha=args.alpha,
        do_fwer=args.vertex_fwer,
        seed=args.seed,
        contrast_factor=args.contrast_factor,
        level_a_req=args.level_a,
        level_b_req=args.level_b,
        covariates=cov_dict,
        include_allometry=args.allometry,
        longitudinal_cov=long_cov,
        target_field=args.target_field,
        log_cs=log_cs,
        raw_cs=raw_cs,
        cs_src=cs_src,
    )

    print(core.format_group_stats_report_core(result))

    out_dir = args.out or os.path.join(args.atlas_dir, "group_stats_export")
    written = core.export_group_stats_bundle(result, out_dir)
    print(f"\nExported bundle to: {written['out_dir']}")
    if written.get("previous_classifier"):
        print(f"Earlier classifier deactivated and preserved at {written['previous_classifier']}")
    for k, p in written.items():
        if k not in ("out_dir", "previous_classifier") and p:
            print(f"  - {k}: {os.path.basename(p)}")
    return 0


def _cmd_validate_ssm(args):
    bundle = core.load_atlas_bundle_from_disk(args.atlas_dir)
    subjects = bundle["X_all"]
    subject_ids = None
    if args.csv:
        raw_rows = core.load_design_rows_from_csv_core(args.csv)
        subjects, subject_ids = core.select_validation_scans(bundle, raw_rows)

    triad = core.compute_ssm_validation_triad(
        subjects,
        subject_ids=subject_ids,
        n_specificity_samples=args.samples,
        seed=args.seed,
    )
    print(core.format_ssm_validation_report(triad))

    out_csv = args.out or os.path.join(args.atlas_dir, "ssm_validation_triad.csv")
    core.export_ssm_validation_csv(triad, out_csv)
    print(f"\nWrote: {out_csv}")
    return 0


def _cmd_surface_scalars(args):
    bundle = core.load_atlas_bundle_from_disk(args.atlas_dir)
    fields = args.fields or ["wall_thickness_mm", "mean_curvature", "gaussian_curvature"]
    want_t = "wall_thickness_mm" in fields
    want_c = ("mean_curvature" in fields) or ("gaussian_curvature" in fields)
    scalars = core.compute_cohort_surface_scalars(
        bundle["X_all"],
        bundle["tmpl"]["faces"],
        compute_thickness=want_t,
        compute_curvature=want_c,
    )

    out_dir = args.out or os.path.join(args.atlas_dir, "surface_scalars_export")
    os.makedirs(out_dir, exist_ok=True)

    mean_scalars = {}
    for fname in fields:
        if fname in scalars:
            mat = scalars[fname]
            mean_scalars[f"{fname}_mean"] = np.mean(mat, axis=0)
            mean_scalars[f"{fname}_sd"] = np.std(mat, axis=0, ddof=1 if mat.shape[0] > 1 else 0)
    mean_vtk = os.path.join(out_dir, "cohort_surface_scalars_mean.vtk")
    core.write_vtk_polydata_standalone(
        mean_vtk, bundle["ssm"]["meanShape"], bundle["tmpl"]["faces"], scalars=mean_scalars
    )

    csv_path = os.path.join(out_dir, "cohort_surface_scalars_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["subject"]
        for fname in fields:
            header += [f"{fname}_mean", f"{fname}_median", f"{fname}_sd", f"{fname}_p95"]
        w.writerow(header)
        for i, ent in enumerate(bundle["entries"]):
            row = [ent["name"]]
            for fname in fields:
                vals = scalars[fname][i]
                row += [
                    f"{float(np.mean(vals)):.6f}",
                    f"{float(np.median(vals)):.6f}",
                    f"{float(np.std(vals)):.6f}",
                    f"{float(np.percentile(vals, 95)):.6f}",
                ]
            w.writerow(row)

    print(f"Computed surface scalars ({', '.join(fields)}) for {len(bundle['entries'])} subjects.")
    print(f"  Mean VTK: {mean_vtk}")
    print(f"  Summary CSV: {csv_path}")
    return 0


def _cmd_classify_subject(args):
    clf = core.load_group_classifier(args.classifier)
    if clf is None:
        raise FileNotFoundError(f"Could not load classifier: {args.classifier}")
    pc_scores = None

    if args.subject.lower().endswith(".json"):
        with open(args.subject, "r", encoding="utf-8") as f:
            data = json.load(f)
        pc_scores = np.asarray(core.checked_projection_scores(data), dtype=np.float64)
        identity = data["modelIdentity"]
    else:
        if not args.atlas_dir:
            raise ValueError("--atlas-dir is required when classifying a .vtk mesh directly.")
        ssm = core.load_ssm_model_standalone(args.atlas_dir)
        identity = ssm["modelIdentity"]
        # Training meshes are stored at export precision. Use the original fitted
        # scores in report order after verifying the complete atlas on disk.
        rows = {os.path.realpath(e["path"]): i
                for i, e in enumerate(core.checked_subject_entries(args.atlas_dir, ssm))}
        row = rows.get(os.path.realpath(args.subject))
        if row is None or not ssm["verifiedFiles"]:
            raise ValueError("For unseen subjects use the QA-checked projection JSON")
        pc_scores = ssm["pcScores"][row]

    res = core.score_projected_subject(pc_scores, clf, model_identity=identity)
    print(core.format_classification_report(res))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nWrote: {args.out}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="ims_stats_cli",
        description="Headless scientific statistics & SSM validation CLI for Implicit Minimal Surfaces.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_gs = sub.add_parser("group-stats", help="Run RRPP Procrustes ANOVA / MANCOVA / Longitudinal / LDA / Scalar stats.")
    p_gs.add_argument("--atlas-dir", required=True, help="Path to atlas output directory containing atlas_template.vtk and ssm_modes.bin.")
    p_gs.add_argument("--csv", required=True, help="Design CSV with subject, factor_a, optional factor_b, subject_id, and covariates.")
    p_gs.add_argument("--design", choices=["one_way", "two_way"], default="one_way")
    p_gs.add_argument("--factor-a-name", default="Factor A")
    p_gs.add_argument("--factor-b-name", default="Factor B")
    p_gs.add_argument("--covariate", action="append", default=[], help="Continuous covariate column name (repeatable).")
    p_gs.add_argument("--primary-covariate", default="", help="Covariate used for longitudinal interaction (default: Time).")
    p_gs.add_argument("--allometry", action="store_true", help="Include log(CentroidSize) allometry control covariate.")
    p_gs.add_argument("--longitudinal", action="store_true", help="Include Group*Time longitudinal interaction term.")
    p_gs.add_argument("--target-field", choices=["3d_shape", "wall_thickness_mm", "mean_curvature", "gaussian_curvature"], default="3d_shape")
    p_gs.add_argument("--k-modes", type=int, default=0, help="Number of PC modes (0 = auto).")
    p_gs.add_argument("--n-perms", type=int, default=1000)
    p_gs.add_argument("--alpha", type=float, default=0.05)
    p_gs.add_argument("--seed", type=int, default=42)
    p_gs.add_argument("--contrast-factor", choices=["factor_a", "factor_b", "cell"], default="factor_a")
    p_gs.add_argument("--level-a", default="")
    p_gs.add_argument("--level-b", default="")
    p_gs.add_argument("--vertex-fwer", action="store_true", help="Also compute vertex max-T^2 permutation FWER.")
    p_gs.add_argument("--out", default="", help="Output directory (default: <atlas_dir>/group_stats_export).")
    p_gs.set_defaults(func=_cmd_group_stats)

    p_val = sub.add_parser("validate-ssm", help="Compute 3-metric SSM Validation Triad (Compactness, Generalization, Specificity).")
    p_val.add_argument("--atlas-dir", required=True)
    p_val.add_argument("--csv", default="", help="Optional complete design CSV. Include a subject_id for every included scan, and mark exclusions with include=0.")
    p_val.add_argument("--samples", type=int, default=200, help="Monte Carlo samples for Specificity.")
    p_val.add_argument("--seed", type=int, default=42)
    p_val.add_argument("--out", default="", help="Output CSV path (default: <atlas_dir>/ssm_validation_triad.csv).")
    p_val.set_defaults(func=_cmd_validate_ssm)

    p_sc = sub.add_parser("surface-scalars", help="Compute local wall thickness and cotangent mean/Gaussian curvature across a cohort.")
    p_sc.add_argument("--atlas-dir", required=True)
    p_sc.add_argument("--fields", nargs="+", choices=["wall_thickness_mm", "mean_curvature", "gaussian_curvature"], default=None)
    p_sc.add_argument("--out", default="", help="Output directory (default: <atlas_dir>/surface_scalars_export).")
    p_sc.set_defaults(func=_cmd_surface_scalars)

    p_cl = sub.add_parser("classify-subject", help="Score a projected or training subject against group_classifier.json.")
    p_cl.add_argument("--classifier", required=True, help="Path to group_classifier.json.")
    p_cl.add_argument("--subject", required=True, help="Projection JSON with model identity and raw pcScoresMM, or an atlas training VTK.")
    p_cl.add_argument("--atlas-dir", default="", help="Atlas directory (required only when --subject is a .vtk mesh).")
    p_cl.add_argument("--out", default="", help="Optional output JSON path.")
    p_cl.set_defaults(func=_cmd_classify_subject)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
