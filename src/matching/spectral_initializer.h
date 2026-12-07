#pragma once

#include "matching/minimal_matching.h"

#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <vector>

namespace minimalmatching
{
    struct SpectralInitOptions
    {
        int numEigenfunctions = 60;         // non-trivial Laplace-Beltrami eigenfunctions (excluding constant mode)
        int initialMapDim = 18;             // initial functional map dimension k0 (including constant mode)
        int zoomOutStep = 3;                // ZoomOut spectral upsampling increment
        int numHKS = 16;                    // log-spaced Heat Kernel Signature scales
        int numWKS = 32;                    // log-spaced Wave Kernel Signature energy levels
        double laplacianCommWeight = 1.0;   // ||C Lambda_A - Lambda_B C||_F^2 weight
        double descCommWeight = 0.25;       // multiplicative descriptor commutativity weight
        double landmarkWeight = 6.0;        // weight for landmark geodesic descriptors
        double orientationDescWeight = 1.5; // weight for intrinsic orientation-sensitive 2-form descriptors
        bool localSimilarityRefinement = true; // pose- & bending-invariant local-patch Umeyama + normal refinement
        int localSimilarityRings = 3;          // k-ring neighborhood size for local patch similarity fitting
        int numThreads = 0;                 // 0 = hardware concurrency
        bool verbose = false;
    };

    struct SpectralInitResult
    {
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex> vertexMapAtoB;
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex> vertexMapBtoA;
        geometrycentral::surface::VertexData<geometrycentral::surface::Face> targetFaceAtoB;
        geometrycentral::surface::VertexData<geometrycentral::surface::Face> targetFaceBtoA;

        Eigen::MatrixXd C_AtoB; // functional map pulling functions on A -> B
        Eigen::MatrixXd C_BtoA; // functional map pulling functions on B -> A
        Eigen::VectorXd evalsA; // size 1 + kMax (evalsA(0) = 0)
        Eigen::VectorXd evalsB; // size 1 + kMax (evalsB(0) = 0)
        Eigen::MatrixXd evecsA; // (nVA x (1 + kMax)), M_A-orthonormal on unit-area A
        Eigen::MatrixXd evecsB; // (nVB x (1 + kMax)), M_B-orthonormal on unit-area B
        Eigen::MatrixXd embA_in_B; // evecsA * C_BtoA (continuous embedding of A in B's spectral space)
        Eigen::MatrixXd embB_in_A; // evecsB * C_AtoB (continuous embedding of B in A's spectral space)

        double spectralSolveMs = 0.0;
        double fmapZoomOutMs = 0.0;
        double orientationScore = 0.0;
        double maxEigResidualA = 0.0;
        double maxEigResidualB = 0.0;
    };

    // Options for the PCA-candidate branch of computeProcrustesInitialization (the branch taken
    // when fewer than three landmark centroids are available). detectMirror and mirrorDetectRatio
    // only add diagnostics; poseTieRelTol changes the chosen pose only when several candidates tie.
    struct ProcrustesInitOptions
    {
        bool detectMirror = true;        // also score the reflected (improper) PCA candidates; never used as the pose
        double mirrorDetectRatio = 0.75; // mirrorSuspected if bestImproperPoseCost < ratio * bestProperPoseCost
        double poseTieRelTol = 0.02;     // proper candidates within this relative cost of the best are tied; <= 0 disables
    };

    struct ProcrustesInitResult
    {
        geometrycentral::surface::VertexData<geometrycentral::Vector3> alignedPosA;
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex> vertexMapAtoB;
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex> vertexMapBtoA;
        geometrycentral::surface::VertexData<geometrycentral::surface::Face> targetFaceAtoB;
        geometrycentral::surface::VertexData<geometrycentral::surface::Face> targetFaceBtoA;

        double scale = 1.0;
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d translation = Eigen::Vector3d::Zero();
        double rmsSurfaceErr = 0.0;

        // Mirror detector (PCA-candidate branch only; all stay at their defaults in the
        // three-or-more-landmark branch and, for the improper cost and the flag, when
        // opts.detectMirror is false). Both costs are the lowest pose cost after the same
        // pipeline: score every PCA candidate, keep the best four, 6 ICP iterations each.
        double bestProperPoseCost = 0.0;
        double bestImproperPoseCost = 0.0;      // lowest cost over reflected candidates
        bool mirrorSuspected = false;           // bestImproperPoseCost < opts.mirrorDetectRatio * bestProperPoseCost
                                                // (and bestProperPoseCost above a 1e-9 * var(B) noise floor)

        // Pose ambiguity, counted on the PCA candidates as scored before any ICP.
        int nearTiedProperPoses = 1;            // candidates within opts.poseTieRelTol of the best, including the best
        bool poseAmbiguous = false;             // nearTiedProperPoses > 1
        double chosenRotationAngleDeg = 0.0;    // rotation angle of the chosen alignment
    };

    // Compute the lowest kMax non-trivial generalized eigenpairs of the unit-area-normalized
    // 2D cotan Laplace-Beltrami operator (L, M) using Shift-and-Invert Block Lanczos.
    // Outputs have 1 + kMax columns/entries, with column 0 = constant mode (lambda_0 = 0).
    double computeCotanLaplaceEigenbasis(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        geometrycentral::surface::IntrinsicGeometryInterface& geom,
        int kMax,
        Eigen::VectorXd& outEvals,
        Eigen::MatrixXd& outEvecs,
        Eigen::VectorXd& outUnitMassDiag,
        double& outSurfaceArea);

    // Pose- and scale-invariant correspondence initializer via cotan Laplace-Beltrami
    // eigenfunctions, HKS/WKS + optional multiscale extrinsic mean-curvature + landmark geodesic
    // + orientation-sensitive descriptors, Functional Maps with commutativity, and bidirectional ZoomOut.
    SpectralInitResult computeSpectralInitialization(
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        geometrycentral::surface::IntrinsicGeometryInterface& geomA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        geometrycentral::surface::IntrinsicGeometryInterface& geomB,
        const std::vector<Landmark>& landmarks = {},
        const SpectralInitOptions& opts = {},
        geometrycentral::surface::VertexPositionGeometry* extGeomA = nullptr,
        geometrycentral::surface::VertexPositionGeometry* extGeomB = nullptr);

    struct InitCandidateMetrics
    {
        double flipFraction = 1.0;    // fraction of mapped triangles inverted relative to target surface normals
        double roundTripErr = 1.0;    // scale-normalized symmetric round-trip error
        double localEdgeDist = 1.0;   // scale-normalized 2-ring chord distortion
        double globalRmsAlign = 1.0;  // scale-normalized RMS after optimal Umeyama similarity fit
        double combinedScore() const
        {
            return 2.0 * flipFraction + 1.5 * roundTripErr + 1.0 * localEdgeDist + 0.75 * globalRmsAlign;
        }
    };

    // Pose- and scale-invariant local-patch similarity (trimmed Umeyama + normal-aware)
    // refinement of an arbitrary bidirectional vertex map on intrinsic meshes.
    void refineVertexMapLocalSimilarity(
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshA,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomA,
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshB,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomB,
        geometrycentral::surface::VertexPositionGeometry& extGeomA,
        geometrycentral::surface::VertexPositionGeometry& extGeomB,
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& inOutVMapAtoB,
        geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& inOutVMapBtoA,
        geometrycentral::surface::VertexData<geometrycentral::surface::Face>& outTargetFaceAtoB,
        geometrycentral::surface::VertexData<geometrycentral::surface::Face>& outTargetFaceBtoA,
        int kRings = 3,
        int numThreads = 0);

    // Evaluate pose-, scale-, and bending-aware geometric quality of an initial correspondence candidate
    // for automatic Full-Auto candidate selection.
    InitCandidateMetrics evaluateInitCandidateGeometry(
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshA,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomA,
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshB,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomB,
        geometrycentral::surface::VertexPositionGeometry& extGeomA,
        geometrycentral::surface::VertexPositionGeometry& extGeomB,
        const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vMapAtoB,
        const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vMapBtoA);

    // Pose- and scale-invariant local-patch similarity (trimmed Umeyama + normal-aware)
    // refinement seeded by a global spectral correspondence. Preserves arbitrary global pose,
    // scale, and large non-rigid bending while resolving fine thin-wall / small-foramen features
    // below the spectral eigenfunction wavelength cutoff.
    void refineSpectralCorrespondenceLocalSimilarity(
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshA,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomA,
        geometrycentral::surface::ManifoldSurfaceMesh& intrMeshB,
        geometrycentral::surface::IntrinsicGeometryInterface& intrGeomB,
        geometrycentral::surface::VertexPositionGeometry& extGeomA,
        geometrycentral::surface::VertexPositionGeometry& extGeomB,
        SpectralInitResult& inOutSpecRes,
        int kRings = 3,
        int numThreads = 0);

    // Optional Similarity-Procrustes + ICP pre-alignment mode (uses landmarks if >= 3 point/curve
    // centroids are available, otherwise PCA principal-axis alignment across proper SO(3) candidates
    // + normal-aware bidirectional ICP). Pass extGeomA/extGeomB when meshA/meshB are intrinsic
    // triangulations so true extrinsic surface normals are used.
    //
    // In the PCA branch the result also reports whether B looks like a mirror image of A
    // (mirrorSuspected) and whether several proper poses fit equally well (poseAmbiguous).
    // Neither condition throws; the caller decides. With several tied poses the one with the
    // smallest rotation angle is chosen; with a single clear winner the pose is unaffected by opts.
    ProcrustesInitResult computeProcrustesInitialization(
        geometrycentral::surface::ManifoldSurfaceMesh& meshA,
        const geometrycentral::surface::VertexData<geometrycentral::Vector3>& posA,
        geometrycentral::surface::ManifoldSurfaceMesh& meshB,
        const geometrycentral::surface::VertexData<geometrycentral::Vector3>& posB,
        const std::vector<Landmark>& landmarks = {},
        int icpIterations = 25,
        int numThreads = 0,
        geometrycentral::surface::VertexPositionGeometry* extGeomA = nullptr,
        geometrycentral::surface::VertexPositionGeometry* extGeomB = nullptr,
        const ProcrustesInitOptions& opts = {});
} // namespace minimalmatching
