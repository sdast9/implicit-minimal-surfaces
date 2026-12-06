#pragma once

#include "linebundle/cohomology.h"
#include "linebundle/poincare_bundle.h"
#include "matching/banded_poincare_solver.h"
#include "matching/minimal_matching.h"
#include "matching/spectral_initializer.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <vector>

namespace minimalmatching
{
    // Process-wide high-water resident set size in MiB (macOS/Linux).
    double getProcessPeakRssMB();

    // Prompt the allocator to return large freed pages to the OS between solver phases.
    void releaseUnusedHeapPages();

    struct CoarseToFineOptions
    {
        size_t targetCoarseVertices = 1600;
        int bandRings = 0; // 0 = auto: clamp(round(1.9 * h_c / h_f), 5, 7)
        InitMode initMode = InitMode::AUTO;
        BaseCurvatureMode baseCurvature = BaseCurvatureMode::ARAKELOV;
        bool optimizeFlatHolonomy = true;
        bool initializeFlatHolonomyFromMap = true;
        double doubleWellCoeff = 20.0;
        int coarseMaxIterations = 350;
        int fineMaxIterations = 300;
        int fineMaxRecenterPasses = 1;
        int lbfgsMemSize = 4;
        std::vector<double> fineEpsSchedule; // empty = automatic resolution-aware schedule
        int numThreads = 0;
        bool verbose = true;
        const Eigen::MatrixXi* explicitFinePhi = nullptr;
        SpectralInitOptions spectralOpts;
        bool useCustomSpectralOpts = false;
    };

    struct CoarseToFineStats
    {
        int genus = 0;
        size_t fineVA = 0;
        size_t fineVB = 0;
        size_t coarseVA = 0;
        size_t coarseVB = 0;
        double coarseMeanEdge = 0.0;
        double fineMeanEdge = 0.0;
        int bandRings = 0;
        size_t bandEntriesInterior = 0;
        size_t bandEntriesTotal = 0;
        size_t collarDegOkA = 0;
        size_t collarDegOkB = 0;
        size_t collarTouchA = 0;
        size_t collarTouchB = 0;
        int recenterPasses = 0;

        bool coarsePhiSymplectic = false;
        bool coarsePhiReverseConsistent = false;
        bool finePhiSymplectic = false;
        bool finePhiReverseConsistent = false;
        int finePhiUnanimousCols = 0;
        int finePhiRepairedCols = 0;
        InitMode chosenInitMode = InitMode::AUTO;

        double coarseDecimateMs = 0.0;
        double coarseSolveMs = 0.0;
        double upsampleMs = 0.0;
        double fineSetupMs = 0.0;
        double fineInitMs = 0.0;
        double fineSolveMs = 0.0;
        double fineExtractMs = 0.0;
        double totalMs = 0.0;

        double finalEnergy = 0.0;
        int lbfgsRet = 0;
        int lbfgsIters = 0;
        int blopexMatvecs = 0;
        double peakRssMB = 0.0;

        std::vector<double> fineEpsScheduleUsed;
        ExtractionStats extractionStats;
        CurvatureGuardStats arakelovGuardA;
        CurvatureGuardStats arakelovGuardB;
    };

    struct CoarseToFineResult
    {
        geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint> extPosA;
        geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint> extPosB;
        geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint> upsampledExtPosA;

        Eigen::MatrixXi finePhi;
        Eigen::MatrixXi inducedFinePhi;
        bool finePhiExact = false;
        geometrycentral::Vector<double> flatHolonomyA;
        geometrycentral::Vector<double> flatHolonomyB;

        CoarseToFineStats stats;
    };

    // End-to-end Coarse-to-Fine Multiresolution Poincare Bundle Correspondence Solver:
    //   Stage A: Topology-preserving decimation -> dense coarse solve -> coarse extrinsic maps
    //   Stage B: Normal-aware smooth barycentric upsampling onto fine extrinsic & intrinsic Delaunay meshes
    //   Stage C: Fine EW cohomology + consensus fine Phi + fine Poincare bundle + O(K|V|) BandedPoincareSolver
    CoarseToFineResult runCoarseToFineMatching(
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        const std::vector<Landmark>& landmarks = {},
        const CoarseToFineOptions& opts = {});

    struct WarmStartHint
    {
        const geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>* prevExtPosA = nullptr;
        const geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>* prevExtPosB = nullptr;
        const Eigen::MatrixXi* prevFinePhi = nullptr;
        const Eigen::MatrixXi* exactFinePhi = nullptr; // if non-null & symplectic for new (cohomA, cohomB), used directly!
        int bandRings = 5;
        bool singlePolishStage = false;
    };

    // Fast warm-started banded Poincare refinement for closed g >= 1 meshes given a prior
    // bijective correspondence (e.g., outer iteration t >= 2 of cohort atlas Fréchet mean estimation).
    // Completely skips decimation, coarse solve, and spectral/Procrustes initialization.
    CoarseToFineResult runWarmStartedBandedRefinement(
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::VertexPositionGeometry& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::VertexPositionGeometry& geomB,
        const WarmStartHint& hint,
        const std::vector<Landmark>& landmarks = {},
        const CoarseToFineOptions& opts = {});
} // namespace minimalmatching
