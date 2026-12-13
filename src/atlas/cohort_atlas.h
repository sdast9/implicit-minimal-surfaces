#pragma once

#include "atlas/shape_model.h"
#include "utilities/registration_qa.h"
#include "matching/coarse_to_fine.h"
#include "matching/minimal_matching.h"
#include "topology/topology_preflight.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace minimalmatching
{
    struct SubjectEntry
    {
        std::string name;
        std::string meshPath;
        std::string landmarkPath; // optional sidecar (.mrk.json, .fcsv, or .pinned)
    };

    struct CohortAtlasOptions
    {
        int outerIterations = 2;             // 1 = single-pass; 2-3 = iterative Fréchet mean
        bool shapeSpace = true;              // true = Shape Space (rigid + isotropic scale); false = Form Space
        bool keepLargestComponent = false;   // automatically drop detached marching-cubes islands
        InitMode initMode = InitMode::AUTO;
        BaseCurvatureMode baseCurvature = BaseCurvatureMode::ARAKELOV;
        size_t targetCoarseVertices = 1600;
        int bandRings = 0;                   // 0 = auto for iter 1 coarse-to-fine
        int warmStartBandRings = 5;          // tighter band for warm-started iter >= 2
        size_t denseThresholdVertices = 2500;// use CoarseToFine when g >= 1 && maxV > threshold
        int templateIndex = -1;              // -1 = auto medoid selection
        std::string templatePath = "";       // optional explicit template mesh path (cohort member or external file)
        std::string templateLandmarkPath = ""; // optional landmark file for external template mesh
        bool fixedTemplate = false;          // if true, keep template fixed (1 registration pass, no Frechet mean template update)
        bool supplementAutoAnchors = false;  // opt-in soft auto-anchors outside user landmarks
        int exportPcaModes = 5;
        double pcaExportSigma = 2.0;
        double doubleWellCoeff = 20.0;
        int numThreads = 0;
        int subjectWorkers = 0;              // 0 = auto concurrent subjects, 1 = sequential
        double maxWorkerMemoryMB = 1400.0;   // memory budget for auto subjectWorkers sizing
        bool verbose = true;
        double earlyStopShiftInEdges = 0.05;
        bool allowEarlyStopAfterIter1 = false; // true = allow stopping after iter 1 if shift < threshold
        bool computeLOO = true;
        // Explicit diagnostic runs may retain complete maps that fail QA. Their output
        // cannot be used as a normal atlas, even if a later iteration passes.
        bool allowIncomplete = false;

        // Explicit unit-norm penalty schedule (--eps / --eps-schedule). Empty = automatic: the
        // resolution-aware schedule for genus >= 1 and the fixed coefficient 100 for genus 0.
        std::vector<double> epsSchedule;
        int maxIterations = 0; // --max-iters; 0 = solver default
    };

    struct SubjectRegistrationQA
    {
        std::string name;
        int outerIter = 1;
        bool usedWarmStart = false;
        std::string initialization = "none"; // actual initializer, identity or warm
        size_t autoAnchorCount = 0;
        bool succeeded = false;
        bool phiExact = false;
        bool phiSymplectic = false;
        size_t slicesUniqueA = 0;
        size_t slicesTotalA = 0;
        size_t missingA = 0;
        size_t cappedMissingA = 0, cappedMissingB = 0;
        std::vector<OptimizerStage> optimizerStages;
        size_t invertedFacesA = 0;
        size_t totalFacesA = 0;
        double symDirichletA = 0.0;
        size_t slicesUniqueB = 0, slicesTotalB = 0, missingB = 0;
        size_t invertedFacesB = 0, totalFacesB = 0, negativeOnlyB = 0;
        double runtimeMs = 0.0;
        std::string errorMessage;

        // Inputs to the shared quality gate (utilities/registration_qa.h).
        int genus = 0;              // genus of the closed (capped) surface that was solved
        size_t nLandmarks = 0;      // landmark pairs supplied by the user for this subject
        struct NamedSite
        {
            std::string label;
            size_t vertexA, vertexB;
            double snapDistanceA, snapDistanceB;
        };
        std::vector<NamedSite> namedSites;
        std::vector<std::string> coarseFiducialWarnings;
        bool stokesChecked = false; // true when the coarse-to-fine winding check ran
        size_t stokesFailedA = 0;   // template-side slices that failed it
        size_t stokesFailedB = 0;   // subject-side slices that failed it
        size_t negativeOnlyA = 0;   // template-side slices holding only a -1 vortex
        size_t nonIntegralWindingA = 0;
        size_t nonIntegralWindingB = 0;
        bool poseAmbiguous = false; // the initializer found several equally good poses (symmetric shape)
        bool phiRepaired = false;   // the homology map needed repair and has no independent confirmation
        int phiRepairedCols = 0;
        bool phiRawReverseChecked = false;
        bool phiRawReverseConsistent = true;
        bool phiPostOptRawReverseChecked = false;
        bool phiPostOptRawReverseConsistent = true;
        bool phiNearbyChecked = false;
        double phiHodgeDistortion = 0.0;
        double phiBestNearbyHodgeDistortion = 0.0;
        std::string phiBestNearbySource;
        bool reflectionFitsBetter = false; // a mirrored pose fits better than every rotation
    };

    // The verdict of the shared quality gate for one template -> subject registration.
    // `succeeded` only says that every template vertex received a correspondence; this says whether the
    // correspondence should be trusted.
    inline RegistrationQAVerdict evaluateSubjectQA(const SubjectRegistrationQA& q,
                                                   const RegistrationQAThresholds& th = {})
    {
        RegistrationQAInput in;
        in.genus = q.genus;
        in.nLandmarks = q.nLandmarks;
        in.haveSideB = true;
        in.nSlicesB = q.slicesTotalB;
        in.uniqueB = q.slicesUniqueB;
        in.missingB = q.missingB;
        in.facesB = q.totalFacesB;
        in.invertedB = q.invertedFacesB;
        in.negativeOnlyB = q.negativeOnlyB;
        in.nonIntegralWindingB = q.nonIntegralWindingB;
        in.stokesFailedB = q.stokesFailedB;
        in.nSlicesA = q.slicesTotalA;
        in.uniqueA = q.slicesUniqueA;
        in.missingA = q.missingA;
        in.facesA = q.totalFacesA;
        in.invertedA = q.invertedFacesA;
        in.phiChecked = (q.genus >= 1) && q.succeeded;
        in.phiExact = q.phiExact;
        in.phiRawReverseChecked = q.phiRawReverseChecked;
        in.phiRawReverseConsistent = q.phiRawReverseConsistent;
        in.phiPostOptRawReverseChecked = q.phiPostOptRawReverseChecked;
        in.phiPostOptRawReverseConsistent = q.phiPostOptRawReverseConsistent;
        in.phiNearbyChecked = q.phiNearbyChecked;
        in.phiHodgeDistortion = q.phiHodgeDistortion;
        in.phiBestNearbyHodgeDistortion = q.phiBestNearbyHodgeDistortion;
        in.phiBestNearbySource = q.phiBestNearbySource;
        in.negativeOnlyA = q.negativeOnlyA;
        in.nonIntegralWindingA = q.nonIntegralWindingA;
        in.poseAmbiguous = q.poseAmbiguous;
        in.phiRepaired = q.phiRepaired;
        in.phiRepairedCols = q.phiRepairedCols;
        in.reflectionFitsBetter = q.reflectionFitsBetter;
        in.stokesChecked = q.stokesChecked;
        in.stokesFailedA = q.stokesFailedA;
        RegistrationQAVerdict v = evaluateRegistrationQA(in, th);
        v.warnings.insert(v.warnings.end(), q.coarseFiducialWarnings.begin(), q.coarseFiducialWarnings.end());
        if (q.succeeded && (!q.slicesTotalA || !q.slicesTotalB || !q.totalFacesA || !q.totalFacesB))
            v.failures.push_back("missing bidirectional registration diagnostics");
        if (q.cappedMissingA || q.cappedMissingB)
            v.failures.push_back("missing capped correspondences (A=" + std::to_string(q.cappedMissingA) +
                                 ", B=" + std::to_string(q.cappedMissingB) + ")");
        if (q.succeeded && q.initialization != "identity" && q.optimizerStages.empty())
            v.failures.push_back("no optimizer completion record");
        for (const auto& step : q.optimizerStages)
            if (!step.completed())
                v.failures.push_back(step.stage + " optimizer " + step.reason() + " (ret=" +
                                     std::to_string(step.ret) + ", epsilon=" + std::to_string(step.epsilon) + ")");
        if (!q.succeeded && v.failures.empty())
        {
            v.failures.push_back(q.errorMessage.empty() ? std::string("registration did not complete") : q.errorMessage);
        }
        return v;
    }

    struct CohortAtlasResult
    {
        bool success = false;
        std::string errorMessage;
        bool qaRejected = false;
        bool diagnosticOnly = false;
        CohortTopologyCheck topologyCheck;

        int initialTemplateIndex = 0;
        int completedOuterIterations = 0;
        std::vector<double> iterTemplateShiftMM;
        std::vector<double> iterWallMs;

        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh> templateMesh;
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry> templateGeom;
        std::vector<size_t> templateLandmarkVertices; // 0-based vertex indices on templateMesh (exported as atlas_template.mrk.json/.pinned)

        std::vector<std::vector<size_t>> templateLandmarkGroups; // one ordered group per point or curve
        std::vector<std::string> templateLandmarkLabels; // in group order for named fiducials only
        std::string templateCurveType; // for a Slicer Curve or ClosedCurve
        std::optional<SubjectRegistrationQA> seedRegistration;
        std::vector<std::string> subjectNames;
        std::vector<Eigen::MatrixXd> resampledRawShapes;     // (V_T x 3) in each subject's native space
        std::vector<Eigen::MatrixXd> resampledAlignedShapes; // (V_T x 3) in GPA atlas space
        std::vector<ProcrustesTransform> subjectTransforms;
        std::vector<SubjectRegistrationQA> finalSubjectQA;
        std::vector<std::vector<SubjectRegistrationQA>> allIterQA;

        ShapeModel shapeModel;
        double totalMs = 0.0;
        double peakRssMB = 0.0;
    };

    struct OutOfSampleProjectionResult
    {
        bool success = false;
        std::string errorMessage;
        std::string subjectName;
        bool qaRejected = false;
        bool diagnosticOnly = false;
        SubjectRegistrationQA registrationQA;
        Eigen::MatrixXd resampledRawShape; // (V_T x 3) in subject's native space
        ShapeProjectionResult projection;
        double totalMs = 0.0;
    };

    // Discover mesh files (.vtk, .obj, .ply, .off) from a directory (sorted alphabetically)
    // or a newline/JSON manifest file, pairing sidecar landmark files if present.
    std::vector<SubjectEntry> discoverCohortSubjects(const std::string& dirOrManifest);

    // Run multi-subject Deterministic Fréchet Mean Atlas + GPA + PCA Shape Model from disk entries.
    CohortAtlasResult runCohortAtlas(const std::vector<SubjectEntry>& subjects,
                                     const CohortAtlasOptions& opts = {});

    // Run multi-subject Deterministic Fréchet Mean Atlas + GPA + PCA Shape Model on in-memory meshes.
    CohortAtlasResult runCohortAtlasInMemory(
        const std::vector<std::string>& names,
        std::vector<std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh>>& meshes,
        std::vector<std::unique_ptr<geometrycentral::surface::VertexPositionGeometry>>& geoms,
        const std::vector<std::vector<Landmark>>& subjectLandmarks = {},
        const CohortAtlasOptions& opts = {});

    // Export full 3D Slicer-ready atlas bundle:
    //   atlas_template.vtk (with pointwise_variance, rms_displacement_mm),
    //   subjects/<name>_resampled.vtk (with displacement_mm, displacement_vec),
    //   pca_modes/mode_XX_minus2sd.vtk & mode_XX_plus2sd.vtk,
    //   ssm_model.json, ssm_modes.bin, pc_scores.csv, atlas_report.json.
    bool exportCohortAtlasBundle(const CohortAtlasResult& atlas,
                                 const std::string& outputDir,
                                 const CohortAtlasOptions& opts = {});

    // Out-of-sample projection onto an in-memory atlas template + ShapeModel.
    OutOfSampleProjectionResult projectSubjectOntoAtlasInMemory(
        geometrycentral::surface::ManifoldSurfaceMesh& templateMesh,
        geometrycentral::surface::VertexPositionGeometry& templateGeom,
        const ShapeModel& model,
        geometrycentral::surface::ManifoldSurfaceMesh& subjectMesh,
        geometrycentral::surface::VertexPositionGeometry& subjectGeom,
        const std::string& subjectName,
        const std::vector<Landmark>& landmarks = {},
        const CohortAtlasOptions& opts = {});

    // Load saved atlas_template.vtk + ShapeModel from atlasDir, register subjectMeshPath onto template,
    // project onto PCA basis, and (when outputDir is non-empty) export <subject>_projected.vtk + JSON.
    OutOfSampleProjectionResult projectNewSubjectOntoAtlas(
        const std::string& atlasDir,
        const std::string& subjectMeshPath,
        const std::string& outputDir = "",
        const CohortAtlasOptions& opts = {},
        const std::string& templateLandmarkPath = "",
        const std::string& subjectLandmarkPath = "");
} // namespace minimalmatching
