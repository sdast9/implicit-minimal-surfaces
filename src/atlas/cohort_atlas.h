#pragma once

#include "atlas/shape_model.h"
#include "matching/coarse_to_fine.h"
#include "matching/minimal_matching.h"
#include "topology/topology_preflight.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <memory>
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
        std::string templatePath = "";       // optional explicit template mesh path
        int exportPcaModes = 5;
        double pcaExportSigma = 2.0;
        double doubleWellCoeff = 20.0;
        int numThreads = 0;
        bool verbose = true;
        double earlyStopShiftInEdges = 0.05;
        bool computeLOO = true;
    };

    struct SubjectRegistrationQA
    {
        std::string name;
        int outerIter = 1;
        bool usedWarmStart = false;
        bool succeeded = false;
        bool phiExact = false;
        bool phiSymplectic = false;
        size_t slicesUniqueA = 0;
        size_t slicesTotalA = 0;
        size_t missingA = 0;
        size_t invertedFacesA = 0;
        size_t totalFacesA = 0;
        double symDirichletA = 0.0;
        double runtimeMs = 0.0;
        std::string errorMessage;
    };

    struct CohortAtlasResult
    {
        bool success = false;
        std::string errorMessage;
        CohortTopologyCheck topologyCheck;

        int initialTemplateIndex = 0;
        int completedOuterIterations = 0;
        std::vector<double> iterTemplateShiftMM;
        std::vector<double> iterWallMs;

        std::unique_ptr<geometrycentral::surface::ManifoldSurfaceMesh> templateMesh;
        std::unique_ptr<geometrycentral::surface::VertexPositionGeometry> templateGeom;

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
