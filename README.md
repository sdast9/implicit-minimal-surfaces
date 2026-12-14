# Implicit Minimal Surfaces

This research fork of the [upstream C++ implementation](https://github.com/yousufmsoliman/implicit-minimal-surfaces) explores surface correspondence, atlas construction and statistical shape modeling (SSM).

**Research use only.** Development of the anatomical matcher is paused. The checks below do not establish anatomical accuracy, the validity of population shape models or suitability for clinical use.

## What the checks showed

**Registering a mesh to itself displaced its vertices.** In the [self-match test](tests/repro/transfer.py), the expected displacement was zero. With closest-point initialization and no landmarks, mean displacement was 2.107 synthetic coordinate units from A to B and 2.098 from B to A. Both the identical pair and a separately resampled pair returned `WARN`.

All nine synthetic CTest checks passed on a macOS Release build. The transfer check verifies the report, vertex counts, finite coordinates and absence of a `FAIL` verdict. **It sets no accuracy threshold.** See the [measurements and reproduction steps](docs/RELEASE_CHECKS.md) for the errors in both directions.

| Tested workflow | Observed result on synthetic inputs |
| --- | --- |
| [Command-line example](#run-the-synthetic-example) | A guided pair, a three-surface atlas and a held-out projection returned `PASS`. The projection recorded the SHA-256 digest of the fitted model. |
| [Statistical checks](tests/p0/analysis_repair/test_analysis.py) | Tests for participant grouping and exclusions passed, along with [synthetic classifier and joint model checks](tests/e2e/test_scientific_extensions.py). |
| [Repeatability check](docs/RELEASE_CHECKS.md#a-warning-that-matters) | Four orderings of the same named landmarks, each run twice, produced byte-identical resampled surfaces and model binaries on the tested macOS machine. |
| [Packaged Houdini asset](tests/host/packaged.py) | Headless Houdini 22.0.508 on macOS ran file-based and wired surface examples. The test accepted a matching classifier and rejected one from a different model of the same rank. |

## In development

These areas still need validation, even where the software already exposes controls.

- **Anatomical correspondence** needs independent landmarks and curves, remeshing tests and checks across anatomies. A technical `PASS` cannot establish pointwise accuracy or bijectivity.
- **Mesh robustness and performance** need tests across connected components, open boundaries, high genus, pose changes and mesh sizes. Runtime and memory scaling remain unverified.
- **Atlas and SSM validity** need participant-level evaluation of template bias, mode stability, projection error and generalization.
- **Interactive workflows** need checks of the desktop GUI, interactive landmark picking, viewport playback, background event handling and interoperability with external viewers.
- **Portability** needs separate checks on other platforms and Houdini versions.

See [best practices](docs/BEST_PRACTICES.md) for mesh preparation, independent accuracy measurements and study design.

## Build and run the checks

Start in the repository root. For the macOS build, use a C++20 compiler, CMake, Ninja and LAPACK. The build requests Eigen 3.4.0. The recorded run used a local Eigen checkout. The [model reader](src/atlas/model_reader.h) uses CommonCrypto on macOS and requires OpenSSL Crypto 1.1 or newer elsewhere.

The checks require Python 3.10 or newer with NumPy and SciPy. Keep Python assertions enabled. Initialize submodules if needed.

```sh
git submodule update --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DIMS_ENABLE_CHECKS=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build --parallel 4 --target implicit-minimal-matcher \
  genus-validation ims-optimizer-check ims-scale-check
ctest --test-dir build -L '^ims-synthetic$' --output-on-failure --no-tests=error
```

Inspect `build/tests/repro/transfer-*/displacement.json` for the measured errors. The [Houdini check](docs/RELEASE_CHECKS.md#test-the-packaged-hda) runs separately.

## Run the synthetic example

The [included meshes](tests/blender_validation/fixtures/) use ordered vertex landmarks in `.pinned` files. Run this block from the repository root. It prints a fresh output directory, matches two surfaces, fits an atlas to three training surfaces and projects a fourth surface. Use a filesystem that supports hard links.

```sh
(
  set -e
  matcher="$PWD/build/bin/implicit-minimal-matcher"
  fixtures="$PWD/tests/blender_validation/fixtures"
  out=$(mktemp -d)
  echo "Results in $out"

  "$matcher" "$fixtures/lobe" A.vtk B.vtk --headless --threads 2 \
    --landmarks-a "$fixtures/lobe/A.pinned" --landmarks-b "$fixtures/lobe/B.pinned" \
    --output "$out/pair" --metrics-json "$out/pair/metrics.json"

  "$matcher" --headless --threads 3 --atlas "$fixtures/train" \
    --template 0 --atlas-iters 2 --atlas-workers 2 --output "$out/atlas"

  "$matcher" --headless --threads 3 --atlas-model "$out/atlas" \
    --project-subject "$fixtures/heldout/subject3.vtk" \
    --landmarks-b "$fixtures/heldout/subject3.pinned" --output "$out/project"
)
```

### Read the results

Open these files under the printed directory.

| File | What to inspect |
| --- | --- |
| `pair/metrics.json` | Read `qa.status`, warnings and failures for the pair. |
| `atlas/atlas_report.json` | Check `diagnosticOnly` and each subject's `qa` record. |
| `atlas/ssm_model.json` and `atlas/ssm_modes.bin` | Keep the model summary and fitted binary together with the atlas report. |
| `project/subject3_projection.json` | Check `qa` and compare `modelIdentity.sha256` with the SHA-256 digest of `atlas/ssm_modes.bin`. |

An exit code of `0` can include warnings. In the failed atlas and projection controls the matcher returned `3`. Inspect [registration QA](src/utilities/registration_qa.h), both map directions and optimizer stop reasons before using a result. Reserve `--allow-incomplete` for diagnostics. It can return `0` after a QA failure. Exclude diagnostic runs from model fitting and analysis.

**Migrating older results.** Keep the originals for comparison. Regenerate surface reports with `registrationGate` 2 and joint reports with `jointGate` 2. Rebuild models missing landmark snap evidence. Regenerate projections and refit classifiers using the same fitted model. Editing report versions cannot supply missing evidence.

## Use the Houdini asset

This asset exposes single-surface registration, atlas construction and projection. Standalone curve matching and multipart solves remain in development. Ordered curve **landmarks on surfaces** are a separate input. On an older node with incompatible settings, **Use Supported Surface Settings** switches to single surfaces and clears legacy CLI overrides. Save the original scene first.

1. Load the [packaged SOP](houdini_hda/sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc) and create an **Implicit Minimal Surfaces (Dev)** node.
2. Set **Matcher Binary** to `build/bin/implicit-minimal-matcher` from the same revision. The [runner](houdini_hda/src/ims_runner.py) checks compatibility with `--ims-capabilities`.
3. Choose a dedicated **Work Folder**. For pairwise and atlas input, wire triangle meshes or use OBJ or VTK files. Distance labels assume millimeters. Check adjacent landmark files before solving. Use matching files directly or provide complete picks on the wired surfaces.
4. Leave **Atlas Model Dir** blank when fitting an atlas. For a saved model or projection, select the exact run containing `ssm_modes.bin`. Supply **Subject Landmarks** for a guided projection.
5. Before exporting Output 0, turn off **Show Colormap Legend**, **Show Viewport Labels** and **Show Landmarks in Viewport**. Check the vertex count. In the wired test, landmark overlays alone changed the count from 384 to 420.
6. For **Run SSM Validation Triad**, list every scan in the table or CSV, mark exclusions and supply a participant ID for each included scan. Reuse the same ID across visits. This check reuses the fitted correspondences.

The [host test](tests/host/packaged.py) also checks that a failed projection does not return the previous geometry and that a diagnostic atlas cannot enter normal analysis. See [how to test or rebuild the asset](docs/RELEASE_CHECKS.md#test-the-packaged-hda).

## Citation

The [upstream repository](https://github.com/yousufmsoliman/implicit-minimal-surfaces) provides the following citation for the original method.

```bibtex
@article{Corman:2026:IMS,
  title={Implicit Minimal Surfaces for Bijective Correspondences},
  author={Corman, Etienne and Soliman, Yousuf and Magnet, Robin and Gillespie, Mark},
  journal={ACM Transactions on Graphics},
  volume={45},
  number={4},
  year={2026},
  publisher={ACM}
}
```
