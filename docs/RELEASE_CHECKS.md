# Reproducing the engineering checks

These checks exercise the command-line solver, report readers, statistical tools and packaged Houdini asset using synthetic data. They do not establish anatomical accuracy or qualify a population atlas. See [best practices](BEST_PRACTICES.md) for the independent measurements that would be required.

## Build and test

Start with a recursive checkout and the native dependencies in the [README](../README.md). Use Python 3.10 or newer with NumPy and SciPy and keep Python assertions enabled.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DIMS_ENABLE_CHECKS=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --parallel 4 --target implicit-minimal-matcher genus-validation ims-optimizer-check ims-scale-check
ctest --test-dir build -L '^ims-synthetic$' --output-on-failure --no-tests=error
```

The tests are opt-in. The short-write control uses POSIX file limits and runs on Unix. The small triangular input files in `tests/blender_validation/fixtures` are generated lobe and torus surfaces, with ordered vertex pins. There are no participant inputs in this suite.

- The penalty-scale check exercises a known generalized eigenproblem, varies the random state supplied by the caller and checks that the solver preserves it. Each pair uses a local, deterministic stream for the two inverse iterations. This avoids changes in fitted model digests caused by unrelated uses of the global random generator. Rebuild earlier model bundles because a change in the initial numerical vector can affect an optimization.
- The optimizer, atlas and projection tests check serial and worker runs, intentional iteration limits, warm starts, both map directions, missing and reordered labels, coarse collisions, incomplete writes, stale destinations and failed reloads. The diagnostic override cannot authorize normal statistical analysis.
- The [surface checks](../tests/repro/surface_guards.py) compare template selection by filename and index. They reject missing and ambiguous selections, mixed atlas files, reordered template vertices, invalid model values and artificial cap sites. The open-mesh comparison checks agreement between ordered pins and the same sites identified by name. Dense and coarse-to-fine cases exercise optimizer reporting. A guided torus tests the optional supplementary anchors.
- The statistical tests cover participant grouping, explicit exclusions, incomplete covariates, non-estimable designs, joint alignment, report compatibility and classifier rejection for incompatible models or invalid scores.
- The transfer test records QA, process status and displacement from known coordinates in both directions. Find `transfer-*/displacement.json` under the test build directory. The test checks the report, output geometry counts, finite positions and absence of a QA failure. It has **no numerical accuracy threshold**.

### A warning that matters

The unmarked transfer control uses closest-point initialization on an asymmetric analytic surface. It duplicates one mesh, then separately rotates the sampling grid before evaluating the same surface. The second comparison includes the effect of approximating a smooth surface with different triangles.

| Input pair | QA | Mean displacement A / B | 95th percentile A / B |
|---|---|---:|---:|
| Identical | WARN | 2.107 / 2.098 | 2.624 / 2.588 |
| Resampled | WARN | 1.242 / 1.252 | 2.053 / 2.060 |

These are synthetic coordinate units from a macOS Release build. The two mesh directions appear separately. In the [publication check](../tests/p0/atlas_repair/probe.py), four orderings of the same named sites repeated twice gave byte-identical resampled surfaces and model binaries on this machine. Cross-platform byte equality remains untested. An engineering check can pass while the known self-match is inaccurate. Preserve the warnings when comparing revisions.

## Test the packaged HDA

Use a licensed Houdini installation with `hython` on the path. Start in the checkout root. This command opens a fresh headless process, uses temporary preferences and leaves the installed HDA and current scene alone.

```sh
testdir=$(mktemp -d)
mkdir -p "$testdir/prefs" "$testdir/packages" "$testdir/temp"
HOUDINI_USER_PREF_DIR="$testdir/prefs/__HVER__" \
HOUDINI_NO_ENV_FILE=1 HOUDINI_PACKAGE_SKIP=1 \
HOUDINI_PACKAGE_DIR="$testdir/packages" HOUDINI_TEMP_DIR="$testdir/temp" \
hython tests/host/packaged.py "$PWD/build/bin/implicit-minimal-matcher" "$testdir"
```

The host check compares the embedded Python module with the source, checks the matcher protocol, runs pairwise registration and atlas construction, projects a held-out surface twice, and verifies that prior output survives. It checks a valid classifier and rejects a classifier bound to a different fitted model of the same rank. It forces failed solves and checks that the last projection is not substituted and a diagnostic atlas cannot enter analysis.

The [interface checks](../tests/host/interface.py) run in the same fresh process. They compare packaged parameter names, types, menu tokens, callback references and internal SOP scripts to the builder. They exercise the resolution controls, wired mesh and landmark inputs, invalid pick rejection, mapped views, linear and ARAP morphs, atlas views, auxiliary outputs, QA exports, session reload and projection with spaces in the filename. A sentinel checks that wired atlas staging leaves an unrelated file intact. A seeded rotation test checks that the permutation step keeps each vertex’s XYZ displacement together.

These tests ran with Houdini 22.0.508 on macOS. The test manually polls a background projection and cancels a separate sleep process after a node rename. It does not operate the graphical event loop, exercise interactive selection, confirm viewport appearance or test other host versions. Check those separately. For geometry counts disable legend, label and landmark overlays.

### Compatibility with existing scenes

- A saved **Matcher Binary** overrides discovery. An older executable may exit with code 1 on `--ims-capabilities` or report protocol 1. Choose the matching binary explicitly, or press **Use Default Matcher**. The button checks `IMS_MATCHER_BIN` if set, otherwise the build next to the asset folder. It clears a saved override only if the selected default passes. Loading a scene never changes the saved path automatically.

- Each surface attempt gets its own input staging, solver log and results. A failed, cancelled or diagnostic attempt should leave the result display empty. Select **Reload Result** for a successful solve with automatic loading off.
- Standalone curve and multipart solves are unavailable in this asset because their atlas writers use an incompatible model layout. Legacy parameter values stay hidden. The reset button explicitly switches the node to single surfaces and clears raw CLI overrides. Use the command-line matcher directly for additional options.
- The asset no longer offers recursive work-folder deletion or conversion of paired landmark files to picks. Use landmark files directly to keep their labels and snap evidence. Export ordered picks in `.pinned` format.
- The participant table must cover every scan for HDA validation. Use the same participant ID for all visits. In the CLI, pass a complete `--csv` to apply grouping and exclusions. Earlier permutation cutoffs may change because the corrected procedure shuffles whole vectors. Recompute them before comparing model ranks.
- Pair the HDA with the same revision of the matcher. Its capability report must include `hdaProtocol` 2 and `atlasManifest` 1. The full run is required for reload. Changes to the template, report, fitted model, guide files or resampled subject files invalidate that run. Rebuild older surface and joint atlases instead of generating a manifest after the fact.
- Choose the template by a unique filename or index for a cohort member. Member landmarks come from the subject sidecar or manifest entry. Reserve `--template-landmarks` for an external mesh with guided subjects. Compare `initialTemplateName` and `initialTemplateIndex` against your intended selection.
- Check the selected classifier before interpreting a projection. A completed comparison without a classifier moves the previous active file into a `previous-classifier-*` backup under the export directory. A failed analysis does not publish a new comparison. Check the contrast as well as the fitted model identity.
- For a training VTK, the classification command retrieves the original fitted scores for that verified subject. Use the checked projection JSON for an unseen subject. A training score provides no independent evidence of predictive performance.
- A group design must cover every scan with explicit exclusions. An optional `include` column accepts 0 or 1, including decimal forms, or yes/no and true/false. Supply complete numeric values for requested covariates. For longitudinal CLI analysis, use `--primary-covariate` to name the time column if it differs from `Time`. The group analysis rejects rank-deficient tests and tests without residual degrees of freedom.

To regenerate the package after modifying the builder or embedded modules, run `hython houdini_hda/build_hda.py` in a development checkout. This replaces the checkout's packaged asset. Retest the resulting file in a separate process.
