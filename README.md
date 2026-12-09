# Implicit Minimal Surfaces — Anatomical Atlas, SSM & Correspondence Suite

![Banner](https://www.yousufsoliman.com/img/implicit-minimal-surface-banner.png)

A **manifold-intrinsic alternative to Deformetrica** for bijective surface correspondence, multi-subject deterministic atlas (Fréchet mean template) estimation, Statistical Shape Modeling (Procrustes GPA + PCA), continuous Linear/ARAP morphing, and out-of-sample projection on complex **high-genus ($g \ge 0$)** and **open-boundary ($b \ge 1$)** anatomical surfaces.

This repository is an extended fork of [`yousufmsoliman/implicit-minimal-surfaces`](https://github.com/yousufmsoliman/implicit-minimal-surfaces), the official C++ implementation of:

> [_Implicit Minimal Surfaces for Bijective Correspondences_](https://www.yousufsoliman.com/projects/download/ImplicitMinimalSurfaces.pdf)  
> Etienne Corman, Yousuf Soliman, Robin Magnet, and Mark Gillespie  
> _ACM Transactions on Graphics_ 45 (4) | **SIGGRAPH 2026**

### What This Fork Adds

- **Arbitrary High-Genus Surfaces ($g \ge 1$):** Exact non-separable Poincaré line bundle $L_\Phi$ + joint $4g$ Picard-torus flat-holonomy optimization (validated up to $g = 22$ anatomical pelvis + sacrum meshes).
- **Coarse-to-Fine Multiresolution & Sparse Banded $k$-Ring Solver:** $O(K|V|)$ memory and compute scaling — registers 11k-vertex, $g = 22$ meshes in ~30 s and ~1.1–1.4 GB RAM.
- **Open-Boundary Surfaces ($b \ge 1$):** Automatic hole capping and monotone arc-length uncapping that preserves boundary loops.
- **Full-Auto (`--init-mode auto`) & Slicer Landmark I/O:** Zero-landmark registration with mirror/symmetry pose checks, alongside interactive **Point & Geodesic-Curve Landmarks** and **3D Slicer** `.mrk.json` / `.fcsv` / `.vtk` (`POINT_DATA`) I/O with LPS/RAS coordinate handling.
- **Cohort Atlas, Statistical Shape Model (SSM) & Out-of-Sample Projection:** Deterministic Fréchet mean template estimation in Shape Space or Form Space, Procrustes PCA mode exploration, continuous Linear/ARAP morphing, and anomaly residual heatmaps.
- **Unified Polyscope + Dear ImGui GUI & Headless CLI:** Two-tab GUI (`Pairwise Matching` and `Cohort Atlas & SSM`) with native macOS file/folder choosers, plus a scriptable headless CLI backed by a unified registration quality gate (`[QA] PASS / WARN / FAIL`).
- **SideFX Houdini SOP HDA (`houdini_hda/`):** Interactive Houdini digital asset wrapping Pairwise Matching, Cohort Atlas & SSM (up to 64 wired inputs), Out-of-Sample Projection, Topology Pre-Flight, and real-time viewport morphing / PCA sliders.

---

## 1. Installation & Build

```bash
git clone --recursive https://github.com/sdast9/implicit-minimal-surfaces.git
cd implicit-minimal-surfaces
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

If you cloned without `--recursive`, initialize submodules first:

```bash
git submodule update --init --recursive
```

Compiled binaries are written to:
- `./build/bin/implicit-minimal-matcher` — Unified GUI & Headless CLI
- `./build/bin/genus-validation` — Automated mathematical & regression validation suite

---

## 2. Interactive GUI Quick Start

Launch the Polyscope + ImGui application in any of three ways:

```bash
# 1. Empty launch (load a mesh pair or cohort directory interactively from the GUI)
./build/bin/implicit-minimal-matcher

# 2. Launch directly into Pairwise Matching on two meshes
./build/bin/implicit-minimal-matcher examples/hands_easy A.obj B.obj

# 3. Launch directly into Cohort Atlas & SSM on a folder of meshes
./build/bin/implicit-minimal-matcher --atlas path/to/cohort_dir
```

### Pairwise Matching Tab
- **Load / Switch Mesh Pair:** Load `.vtk` (legacy binary/ASCII), `.obj`, `.ply`, or `.off` meshes directly from the UI (with native macOS `Browse...` dialogs), plus optional detached-island cleanup (`Keep Largest Component`).
- **Topology Pre-Flight:** Displays `(V, F, components, genus g, boundary loops b)` for both meshes and provides **Highlight Shortest Loops** to visualize handles or boundary loops in 3D whenever topology mismatches occur.
- **Full-Auto & Landmarks:** Runs zero-landmark `Auto` initialization by default for $g \ge 1$, or add interactive **Point Landmarks** and **Shortest-Path Curve Landmarks**, or load/save **3D Slicer** `.mrk.json`, `.fcsv`, or `.pinned` files.
- **Live Continuous Morphing:** Drag the **Morph `t`** slider (`Linear` or `ARAP` polar-SLERP mode, with optional Procrustes alignment) and export multi-frame `.vtk` morph sequences.

### Cohort Atlas & SSM Tab
- **Cohort Pre-Flight Table:** Discovers all meshes (and optional matching sidecar `.mrk.json` / `.fcsv` / `.pinned` landmark files) in a directory or manifest, inspects topology per subject, and highlights any mismatched subject and its shortest loops in 3D.
- **Build Atlas & SSM:** Estimates a deterministic Fréchet mean template in **Shape Space** (rigid + isotropic scale) or **Form Space** (rigid only, preserving physical mm size), then computes a Procrustes PCA Statistical Shape Model.
- **Interactive PCA Mode Explorer:** Drag live **Mode 1 .. 6 ($\pm 3\sigma$)** sliders to deform the Fréchet mean template in real time, toggle `Pointwise Variance` vs `RMS Displacement (mm)` colormaps, overlay/browse registered subjects, morph `Mean <-> Subject`, project a new out-of-sample mesh onto the atlas, and export a full **3D Slicer** bundle.

---

## 3. Headless CLI Reference

### A. Multi-Subject Deterministic Atlas & Statistical Shape Model (`--atlas`)

```bash
./build/bin/implicit-minimal-matcher \
  --atlas path/to/cohort_dir \
  --output path/to/atlas_out \
  --atlas-iters 2 \
  --pca-modes 5 \
  --headless
```

Key options:
- `--atlas <dir_or_manifest>`: Directory of `.vtk`/`.obj`/`.ply`/`.off` meshes (automatically picks up matching sidecar `<stem>.mrk.json`, `.fcsv`, or `.pinned` files) or a text manifest listing one `mesh_path[,landmark_path]` per line.
- `--output <dir>`: Output directory (default: `atlas_export`).
- `--atlas-iters <M>`: Number of outer Fréchet mean iterations (default: `2`; iteration `t >= 2` uses fast warm-started banded refinement).
- `--form-space`: Use rigid-only Form Space GPA (preserving physical mm size); omit for scale-normalized Shape Space GPA.
- `--template <path_or_index>`: Explicit initial template subject (default: automatic cohort medoid).
- `--init-mode auto|spectral|procrustes|closest`: Initialization mode (default: `auto`).
- `--keep-largest-component`: Automatically drop detached island components.
- `--pca-modes <K>`: Number of PCA modes to export as `±2 SD` `.vtk` meshes (default: `5`).
- `--threads <N>`: Worker thread count (`0` = all hardware cores).
- `--atlas-workers <W>`: Concurrent subject registration workers (`0` = auto-sized within memory budget, `1` = sequential).
- `--early-stop-iter1`: Allow stopping after outer iteration 1 if template shift is already below threshold.
- `--no-loo`: Skip Leave-One-Out generalization QA during SSM build for faster runs.

**Exported Slicer-Ready Atlas Bundle (`<output>/`):**
- `atlas_template.vtk` — Fréchet mean template with `POINT_DATA` scalars (`pointwise_variance`, `rms_displacement_mm`).
- `subjects/<name>_resampled.vtk` — Each subject resampled onto common template connectivity with `POINT_DATA` (`displacement_mm` scalar + `displacement_vec` vector).
- `pca_modes/mode_01_minus2sd.vtk`, `mode_01_plus2sd.vtk`, ... — Mode-deformed meshes with `POINT_DATA` (`mode_displacement_mm` + `mode_displacement_vec`).
- `ssm_model.json`, `ssm_modes.bin` — Reloadable PCA shape model & LOO generalization QA metrics.
- `pc_scores.csv` — Per-subject principal component scores (both raw mm and standardized SD units).
- `atlas_report.json` — Per-subject correspondence QA (`slicesUnique`, `invertedFaces`, `symDirichlet`, `phiExact`, `runtimeMs`, `peakRssMB`, and `"qa"` verdict).

### B. Out-of-Sample Subject Projection (`--project-subject`)

```bash
./build/bin/implicit-minimal-matcher \
  --project-subject path/to/new_subject.vtk \
  --atlas-model path/to/atlas_out \
  --output path/to/proj_out \
  --headless
```

Outputs `<name>_projected.vtk` (with `POINT_DATA` `residual_mm` anomaly heatmap and `residual_vec`) and `<name>_projection.json` (PC scores, Mahalanobis distance, Procrustes scale/RMS, mean/median/p95/max residual mm, and `"qa"` verdict).

### C. Pairwise Correspondence & Morph Sequence Export

```bash
./build/bin/implicit-minimal-matcher \
  examples/hands_easy A.obj B.obj \
  --output pairwise_out \
  --init-mode auto \
  --export-morph 11 --morph-mode arap \
  --metrics-json pairwise_out/metrics.json \
  --headless
```

Additional pairwise flags:
- `--landmarks-a <path>` / `--landmarks-b <path>`: Point or curve landmarks (`.mrk.json`, `.fcsv`, or `.pinned`); both must be supplied together.
- `--coarse-to-fine` / `--dense`: Automatically enables Coarse-to-Fine for $g \ge 1$ meshes with $V > 2{,}500$; override explicitly if desired.
- `--coarse-target <V>` (default: `1600`), `--band-rings <k>` (default: `0` = automatic), `--phi <path>` (explicit $2g \times 2g$ symplectic homology matrix).
- `--eps`, `--eps-schedule`, `--max-iters`: Ginzburg-Landau refinement parameters (apply to pairwise, `--atlas`, and `--project-subject`).
- `--export-morph <N>` & `--morph-mode linear|arap`: Writes `morph/morph_000.vtk .. morph_{N-1}.vtk` with `POINT_DATA` displacement fields.

### D. Exit Codes & Quality Verdict

Every headless run ends with a `[QA] PASS`, `[QA] WARN`, or `[QA] FAIL` verdict (also written as a `"qa"` block in `metrics.json`, `atlas_report.json`, and `*_projection.json`):

| Exit code | Meaning |
| :--- | :--- |
| `0` | Success, possibly with warnings. |
| `1` | Usage error, or a failure with no result. |
| `3` | The run finished and wrote outputs, but failed the quality gate (`[QA] FAIL`). |

Pass `--allow-incomplete` to exit `0` even on a quality-gate failure.

| Result | Condition |
| :--- | :--- |
| **FAIL** | Any vertex without a correspondence; vertices lost when caps are removed; winding check failed on any slice; a slice holding only a negative vortex; fewer than 99% of slices unique; more than 1% of faces inverted; map does not induce the homology map it was solved with. |
| **WARN** | Any of the counts above below the failure threshold; homology map that could not be confirmed independently; mirror-image pose fitting better than any rotation; tied symmetric poses; genus 0 with fewer than 3 landmarks. |

### E. Notes on Outputs, Homology Files & Mirror Images

- **Mapped meshes:** Each mapped mesh carries a `mapped_valid` point array. Any unmapped vertex keeps its original position and is listed in `<file>.unmapped_vertices.txt`.
- **Homology map (`.phi`) files:** Saved `.phi` files start with `# basis-A <hex>` and `# basis-B <hex>` basis fingerprints; files written for different/remeshed inputs are rejected (legacy files without headers load with a warning).
- **Mirror images:** The solver computes orientation-preserving maps — left/right anatomical pairs must be mirrored beforehand. At $g \ge 1$, runs stop with exit `1` when the initial map reverses orientation on handles or when no orientation-preserving homology map can be inferred and a reflection fits better; at $g = 0$ or when pose costs alone favor a reflection, a warning is logged.

---

## 4. Houdini SOP HDA (`houdini_hda/`)

The repository includes a SideFX Houdini SOP Digital Asset (`stevenabramowitch::dev::ImplicitMinimalSurfaces::1.0`) in [`houdini_hda/`](houdini_hda/):

- **Pre-built HDA:** [`houdini_hda/sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc`](houdini_hda/sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc)
- **Source modules:** [`houdini_hda/src/`](houdini_hda/src/) (`ims_io.py`, `ims_topology.py`, `ims_runner.py`, `ims_group_stats.py`, `ims_cook.py`) and builder script [`houdini_hda/build_hda.py`](houdini_hda/build_hda.py)

### Installing & Using the HDA
1. Build the C++ `implicit-minimal-matcher` binary (Section 1).
2. In Houdini, install `houdini_hda/sop_stevenabramowitch.dev.ImplicitMinimalSurfaces.1.0.hdanc` via **Assets → Install Asset Library...** (or place it on your `HOUDINI_OTLSCAN_PATH`).
3. Create an **Implicit Minimal Surfaces (Dev)** SOP node inside a Geometry container.
4. **Matcher Binary discovery:** Leave **Matcher Binary** blank to auto-detect in order: `$IMS_MATCHER_BIN` → `../build/bin/implicit-minimal-matcher` relative to the `.hdanc` → `PATH`; or set the path explicitly in the node parameters.

### HDA Capabilities
- **Three Modes:** *Pairwise Matching* (2 inputs), *Cohort Atlas & SSM* (up to 64 wired SOP inputs or a directory/manifest), and *Out-of-Sample Projection*.
- **Non-blocking Background Execution:** Runs the C++ solver asynchronously with live log streaming, cancel button, QA verdict parsing, and automatic cook refresh.
- **Topology Pre-Flight & Overlays:** Computes `(V, F, E, components, boundary loops, genus, non-manifold edges)` directly on `hou.Geometry` and visualizes boundary loops and landmarks in the viewport.
- **Real-Time Viewport Synthesis, Parallel Analysis & Correspondence QA:** Scrub Pairwise `Morph t` (Linear or ARAP), explore Cohort PCA **Modes 1–6 ($\pm 3\sigma$)** and **K-Mode PCA Reconstruction**, filter noise modes via **Monte Carlo Parallel Analysis** (3D-Vertex Permutation [Buja-Eyuboglu] or Isotropic Gaussian [Horn-Wishart]), inspect **Correspondence QA** (overlay, side-by-side, or cohort contact-sheet grid with timeline `$F` scrubbing, surface-error / area-distortion / shear heatmaps, checkerboard/stripe tangential-drift patterns, fixed/auto colorbars, and CSV + VTK QA export), save/reload SSM state, morph `Mean <-> Subject`, and inspect Viridis scalar heatmaps (`displacement_mm`, `rms_displacement_mm`, `pointwise_variance`, `residual_mm`).
- **Statistical Group & 2-Way Factorial Comparison Engine (`ims_group_stats.py`):** 1-Way and 2-Way Factorial designs (with automatic split-plot permutation for repeated Subject IDs), exact full-$3V$ RRPP Procrustes ANOVA, permutation Hotelling's $T^2$ / Pillai's trace MANOVA, mode-by-mode Welch's $t$/ANOVA with BH-FDR & Bonferroni correction, regularized LDA (LOO-CV accuracy, ROC AUC, Mahalanobis $D^2$, 3D discriminant axis), localized vertex-wise 3D Hotelling's $T^2$ + signed normal difference maps, centroid-size/allometry ANOVA, and one-click CSV + VTK export.

### Rebuilding the HDA from Source
After editing files in `houdini_hda/src/`:

```bash
hython houdini_hda/build_hda.py
```

---

## 5. Viewing Exports in 3D Slicer & ParaView

All exported `.vtk` files are standard legacy VTK 4.2 PolyData with embedded `POINT_DATA` arrays:
- **3D Slicer:** Drag and drop `atlas_template.vtk`, `subjects/*_resampled.vtk`, `pca_modes/*.vtk`, or `*_projected.vtk` into Slicer → **Models** module → **Scalars** → enable **Visible** and select `rms_displacement_mm`, `pointwise_variance`, `displacement_mm`, or `residual_mm`.
- **ParaView:** Open any `.vtk` file (or `morph/morph_..vtk` as a time series) and color by any `POINT_DATA` scalar or warp/glyph by `displacement_vec`.

---

## 6. Validation & Verification Suite

Run the automated C++ validation ladder:

```bash
./build/bin/genus-validation --stage fixes    # Regression tests for quality gate, landmarks, uncapping, mirror checks (~2 s)
./build/bin/genus-validation --stage all      # Stages 0–3 & Phase 1
./build/bin/genus-validation --stage phase2a  # VTK, EW basis, Spectral init, Open surfaces
./build/bin/genus-validation --stage phase2b  # Coarse-to-Fine + Banded solver
./build/bin/genus-validation --stage phase3   # Full-Auto, Curves/Slicer I/O, Atlas/SSM, Morph, CLI
./build/bin/genus-validation --stage bench --bench-case g2_574
```

Standalone Python end-to-end measurement helpers are available in [`tests/e2e/`](tests/e2e/) (`mapstats.py`, `meshtool.py`, `procrustes.py`).

---

## 7. Upstream & Alternative Implementations

- **Upstream C++ repository:** https://github.com/yousufmsoliman/implicit-minimal-surfaces
- **MATLAB:** https://github.com/etcorman/implicit-minimal-surfaces
- **Python:** https://github.com/RobinMagnet/implicit-minimal-surfaces

---

## 8. Citation

If this work contributes to your academic research, please cite the original paper:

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
