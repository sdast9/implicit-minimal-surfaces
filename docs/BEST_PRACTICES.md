# Checking anatomical surface correspondence

**Use this fork for research comparisons.** A smooth map can align two boundaries while moving a landmark along the wrong wall. A reverse map can undo that displacement. Neither surface proximity nor a short round trip establishes which anatomical point was reached.

## What prompted this guidance

In development tests of this fork, the matcher moved withheld sites even when given two identical copies of a mesh. The objective decreased while displacement grew during a coarse solve that reached its iteration limit. On the recorded fields, choosing the reported positive root closest to the known answer recovered very little of that error.

These observations concern a separate development build and a small set of prepared surfaces. They motivate the controls below. The [synthetic regression report](RELEASE_CHECKS.md) records a separate measurement on this revision. The tests leave open whether the cause lies in root detection, discretization, optimization or the objective itself.

## Before fitting

1. **Define the measurement.** Record the anatomical part, side, units, coordinate frame, acceptable bias, tail error and required coverage before evaluating new cases. Preserve scale for absolute distances.
2. **Inspect the images and mesh together.** Verify laterality, LPS/RAS conventions, orientation, connected shells, boundaries, true canals and intersections. A connected voxel label can yield several surface shells. Pair anatomical parts explicitly. Review before discarding components, filling holes or closing tunnels.
3. **Keep the unmodified inputs.** For MRI contours or thresholded CT masks, retain uncertain regions for review. After smoothing, a VDB conversion or remeshing, recheck topology, local displacement, thin walls and landmark positions against the source image.
4. **Separate guides from outcomes.** Check transferred names, ordering, triangle support, snap distances and collisions. Reserve independent landmarks, endpoints and ordered curves. Select guides that distinguish plausible maps and that blinded readers can locate reliably. If incompatible assignments remain indistinguishable, withhold the affected measurement.

## Test the pipeline in stages

| Control | What to measure |
|---|---|
| Duplicate the identical mesh in a common pose | Direct displacement from the known position of every vertex and withheld site in each direction. Include a rigid or identity reference. |
| Independently tessellate the same reference | Transfer the same physical queries. Compare with direct nearest-surface queries. Add smoothing or other preparation steps one at a time. |
| Impose known motion | Measure tangential and normal error, signed and absolute length changes, ordered curve errors and coverage. Vary pose, sampling and the family of motion. |
| Test previously unseen participants | Compare with blinded repeat readings and independent segmentations. Show errors by region and subgroup alongside reference uncertainty. |

Record the initial map, coarse levels, fine refinement and exported geometry where available. Compare objectives at fixed weights. Inspect both directions, optimizer stop reasons, missing positions and worst cases. Distinguish an independently fitted reverse map from a numerical inverse.

**Score the result that will be used.** Projection can move a good estimate to a different wall. Keep the raw and projected points, view cross-sections and repeat the intended measurement after each correction. Check for collapsed, inverted and intersecting triangles. Inspect `mapped_valid` before interpreting retained input coordinates.

## Before using an atlas or statistical model

- Inspect every registration and its provenance. A successful process exit can coexist with warnings or an overridden QA failure. Use fresh output locations. Keep failed or incomplete results out of ordinary model fitting and report them in the attempted-case count.
- Keep every scan, remesh and repeat of a participant in the same split. Choose templates, guides, settings and model rank using training participants only. Refit the whole pipeline within each split. Check alignment, scale and the effect of alternative templates.
- Confirm the selected template in the report. A fixed template sets the surface used for registration. The mean of the aligned cohort defines zero displacement for PCA and the starting shape of the mean-to-subject morph.
- Preserve each complete run with its manifest. Do not reorder template vertices or replace any file with the output of a different fit. When moving runs, keep original meshes available for independent visual QA.
- Review the participant table before any analysis. Use explicit exclusions and check the actual time variable, group sizes, missing values and repeated visits. Treat parallel analysis as an exploratory rank choice and reconstruction residuals as fit diagnostics.
- Verify that projections and classifiers use the same fitted model, coordinate convention and score definition. Equal dimensions alone are insufficient.
- Compare held-out anatomical positions, curves and measurements against independent references. On synthetic controls, check recovery of known directions or subspaces. High explained variance can coexist with a wrong deformation mode.
- Evaluate within-subject material motion separately using tracked material references and appropriate mechanical tests. Such tests cannot establish homology across participants.

## Minimum record

Save input hashes, software revision, frame, preparation history, fitting and withheld labels, parameters, random seeds, stop reasons, coverage, errors, failed cases and representative and worst-case views. Document which measurements are supported and why others were withheld.
