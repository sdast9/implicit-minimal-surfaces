#pragma once

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <array>
#include <string>
#include <vector>

namespace minimalmatching
{
    struct ProcrustesTransform
    {
        double scale = 1.0;
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d translation = Eigen::Vector3d::Zero();
        double rmsError = 0.0;
    };

    struct GPAResult
    {
        Eigen::MatrixXd meanShape;                    // (V x 3)
        std::vector<Eigen::MatrixXd> alignedShapes;   // N matrices of (V x 3)
        std::vector<ProcrustesTransform> transforms;  // aligning rawShapes[i] -> meanShape
        double referenceScale = 1.0;                  // mean raw centroid size (physical mm)
        int iterations = 0;
        double finalDelta = 0.0;
    };

    struct LOOGeneralizationEntry
    {
        int numModes = 0;
        double meanError = 0.0;
        double medianError = 0.0;
        double maxError = 0.0;
    };

    struct ShapeModel
    {
        bool diagnosticOnly = false;
        bool shapeSpace = true; // true = rigid + isotropic scale; false = Form Space (rigid only)
        size_t nVertices = 0;
        size_t nSubjects = 0;
        int nModes = 0;
        double referenceScale = 1.0;

        std::vector<std::string> subjectNames;
        Eigen::MatrixXd meanShape;          // (V x 3)
        Eigen::MatrixXd modes;              // (3V x r), orthonormal columns (interleaved x0,y0,z0,...)
        Eigen::VectorXd eigenvalues;        // (r)
        Eigen::VectorXd stdDevs;            // (r) sqrt(eigenvalues)
        Eigen::VectorXd explainedRatio;     // (r)
        Eigen::VectorXd cumulativeRatio;    // (r)
        Eigen::MatrixXd pcScores;           // (N x r) raw scores in mm
        Eigen::MatrixXd pcScoresNormalized; // (N x r) scores in units of sigma_k

        std::vector<double> pointwiseVariance; // (V) trace of 3x3 sample covariance at each vertex
        std::vector<double> pointwiseRmsDisp;  // (V) sqrt(mean_i ||x_i[v] - mean[v]||^2)
        std::vector<LOOGeneralizationEntry> looGeneralization; // populated when N >= 3
        std::string ssmSha256; // present only for models loaded from an exact SSM1 binary
    };

    struct ShapeProjectionResult
    {
        ProcrustesTransform alignment;
        Eigen::MatrixXd alignedShape;       // (V x 3)
        Eigen::VectorXd scores;             // (r) raw scores
        Eigen::VectorXd scoresInStdDevs;    // (r) z_k / sigma_k
        Eigen::MatrixXd reconstructedShape; // (V x 3)
        std::vector<double> residualMag;    // (V) pointwise residual magnitude (mm)
        std::vector<geometrycentral::Vector3> residualVec; // (V) aligned - reconstructed
        double meanResidualMM = 0.0;
        double medianResidualMM = 0.0;
        double p95ResidualMM = 0.0;
        double maxResidualMM = 0.0;
        double mahalanobisDist = 0.0;
    };

    enum class MorphMode
    {
        LINEAR = 0,
        ARAP
    };

    // Convert between geometry-central VertexData<Vector3> and Eigen (V x 3) matrix.
    Eigen::MatrixXd positionsToMatrix(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                                      const geometrycentral::surface::VertexData<geometrycentral::Vector3>& pos);
    geometrycentral::surface::VertexData<geometrycentral::Vector3> matrixToPositions(
        geometrycentral::surface::ManifoldSurfaceMesh& mesh,
        const Eigen::MatrixXd& matV3);

    // Exact Umeyama optimal proper SO(3) rigid (normalizeScale=false) or similarity (normalizeScale=true)
    // Procrustes alignment from srcV3 (V x 3) onto refV3 (V x 3).
    ProcrustesTransform alignProcrustesToReference(const Eigen::MatrixXd& srcV3,
                                                   const Eigen::MatrixXd& refV3,
                                                   bool normalizeScale = true,
                                                   Eigen::MatrixXd* outAlignedV3 = nullptr);

    // Generalized Procrustes Analysis (GPA) over N shapes with identical template vertex indexing.
    // Supports Shape Space (normalizeScale = true, preserving mean cohort physical scale) and
    // Form Space (normalizeScale = false, pure rigid alignment preserving physical mm size).
    GPAResult runGeneralizedProcrustes(const std::vector<Eigen::MatrixXd>& rawShapes,
                                       bool normalizeScale = true,
                                       int maxIterations = 50,
                                       double tol = 1e-9);

    // Build compact N x N Gram-SVD Statistical Shape Model (PCA) + pointwise statistics + LOO QA.
    ShapeModel buildShapeModel(const std::vector<Eigen::MatrixXd>& alignedShapes,
                               const std::vector<std::string>& subjectNames,
                               bool shapeSpace = true,
                               double referenceScale = 1.0,
                               bool computeLOO = true,
                               int maxModes = 0);

    // Instant O(K * V) shape synthesis: meanShape + sum_k c_k * U_k.
    // When scoresAreInStdDevs == true, c_k = scores(k) * stdDevs(k); otherwise c_k = scores(k).
    Eigen::MatrixXd reconstructShapeFromScores(const ShapeModel& model,
                                               const Eigen::VectorXd& scores,
                                               bool scoresAreInStdDevs = true);

    // Procrustes-align a resampled out-of-sample shape onto model.meanShape and project onto PCA basis.
    ShapeProjectionResult projectShapeOntoModel(const ShapeModel& model,
                                                const Eigen::MatrixXd& resampledSubjectV3,
                                                int numModes = -1);

    // Save/load ShapeModel metadata (ssm_model.json), binary basis (ssm_modes.bin), and pc_scores.csv.
    void saveShapeModel(const ShapeModel& model, const std::string& outputDir);
    ShapeModel loadShapeModel(const std::string& atlasDir, bool allowIncomplete = false);

    // Continuous surface morphing between two shapes sharing template connectivity (Linear or ARAP).
    // ARAP interpolates per-triangle polar rotations via SO(3) SLERP + linear stretch and solves
    // a single prefactored SPD cotan Poisson system (~8-15 ms per frame at V = 11,086).
    class SurfaceMorpher
    {
    public:
        void initialize(geometrycentral::surface::ManifoldSurfaceMesh& templateMesh,
                        const Eigen::MatrixXd& posA,
                        const Eigen::MatrixXd& posB,
                        bool procrustesAlignBToA = true,
                        bool alignScale = false);

        bool isInitialized() const { return initialized; }

        void reset()
        {
            initialized = false;
            nV = 0;
            XA.resize(0, 0);
            XB.resize(0, 0);
            faceData.clear();
            ldltValid = false;
        }

        Eigen::MatrixXd evaluate(double t, MorphMode mode = MorphMode::LINEAR) const;

        const Eigen::MatrixXd& startPositions() const { return XA; }
        const Eigen::MatrixXd& endPositions() const { return XB; }
        const ProcrustesTransform& bToATransform() const { return xformBtoA; }

    private:
        struct FaceDeformData
        {
            std::array<size_t, 3> v = {0, 0, 0};
            std::array<double, 3> w = {0.0, 0.0, 0.0}; // positive cotan weight opposite v[0], v[1], v[2]
            Eigen::Quaterniond qRot = Eigen::Quaterniond::Identity();
            Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
            bool valid = false;
        };

        bool initialized = false;
        size_t nV = 0;
        Eigen::MatrixXd XA;
        Eigen::MatrixXd XB;
        Eigen::RowVector3d muA = Eigen::RowVector3d::Zero();
        Eigen::RowVector3d muB = Eigen::RowVector3d::Zero();
        ProcrustesTransform xformBtoA;
        double anchorWeight = 1.0;

        std::vector<FaceDeformData> faceData;
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
        bool ldltValid = false;
    };

    // Export an N-frame morph sequence (morph_000.vtk .. morph_{N-1}.vtk) with POINT_DATA displacement fields.
    void exportMorphSequenceVTK(geometrycentral::surface::ManifoldSurfaceMesh& templateMesh,
                                const SurfaceMorpher& morpher,
                                const std::string& outputDir,
                                int numFrames,
                                MorphMode mode = MorphMode::LINEAR,
                                const std::string& prefix = "morph_",
                                bool binaryVtk = true);
} // namespace minimalmatching
