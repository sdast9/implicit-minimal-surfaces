#pragma once

#include "topology/product_mesh.h"
#include "linebundle/coexact_solver.h"
#include "linebundle/cohomology.h"
#include "linebundle/poincare_bundle.h"

#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"

#include "geometrycentral/surface/vertex_position_geometry.h"

using namespace geometrycentral;
using namespace geometrycentral::surface;
using geometrycentral::Vector3;
using geometrycentral::Vector2;
using geometrycentral::DenseMatrix;
using geometrycentral::SparseMatrix;
using geometrycentral::SquareSolver;

namespace minimalmatching
{
    enum DiscretizationType
    {
        DEC, FEM
    };

    enum BundleType
    {
        SKYSCRAPER = 0,
        SPIN
    };

    enum DoubleWellDiscretizationType
    {
        VERTEX = 0,
        EDGE,
        FACE,
        CELL
    };

    enum CurvatureType
    {
        GAUSSIAN,
        AREA
    };

    enum class InitMode
    {
        CLOSEST = 0,
        SPECTRAL,
        PROCRUSTES,
        AUTO
    };

    inline const char* initModeName(InitMode mode)
    {
        switch (mode)
        {
            case InitMode::AUTO: return "auto";
            case InitMode::SPECTRAL: return "spectral";
            case InitMode::PROCRUSTES: return "procrustes";
            case InitMode::CLOSEST: return "closest";
        }
        return "unknown";
    }

    struct SpectralInitOptions;
    struct SpectralInitResult;
    struct ProcrustesInitResult;

    struct Landmark {
        std::vector<SurfacePoint> pt_A;
        std::vector<SurfacePoint> pt_B;

        double weight = 1.0;

        // Only named one-to-one atlas fiducials carry snap evidence.
        std::string atlasLabel{};
        double snapDistanceA = 0.0, snapDistanceB = 0.0;
    };

    struct MinimalMatchingOptions {
        DiscretizationType laplacianType = FEM;
        DiscretizationType massMatrixType = FEM;

        CurvatureType curvatureAType = GAUSSIAN;
        CurvatureType curvatureBType = GAUSSIAN;

        BundleType bundleType = SPIN;

        DoubleWellDiscretizationType doubleWellType = EDGE;

        double doubleWellCoeff = 1;
        double trivialConnectionBlendingWeight = 1;

        int smoothingIterations = 0;
        int maxIterations = 1000;

        bool vectorized = false;

        // Genus > 0 options
        bool optimizeFlatHolonomy = true;
        bool initializeFlatHolonomyFromMap = true;
        bool removeResidualSliceHolonomyOnInit = true;
        bool useBfsWarmStart = true;
        bool supplementAutoAnchors = false; // opt-in: keep soft salient auto-anchors far from sparse user landmarks
        BaseCurvatureMode poincareBaseCurvature = BaseCurvatureMode::ARAKELOV;
        int arakelovSmoothingSteps = 0;
        double maxSafeFaceCurvature = 0.25 * M_PI;
        int numThreads = 0; // 0 = std::thread::hardware_concurrency(), 1 = deterministic single-threaded
        bool verbose = true;
    };

    struct ExtractionStats
    {
        size_t nSlicesA = 0;
        size_t nSlicesB = 0;
        size_t uniquePlusOneA = 0;
        size_t uniquePlusOneB = 0;
        size_t missingA = 0;
        size_t extraVortexSlicesA = 0;
        size_t missingB = 0;
        size_t extraVortexSlicesB = 0;
        int totalPosZerosA = 0;
        int totalNegZerosA = 0;
        int totalPosZerosB = 0;
        int totalNegZerosB = 0;
        // Slices that contain no +1 vortex but at least one -1 vortex. The position reported for such a
        // slice is the location of a -1 vortex, which is not a correspondence.
        size_t negativeOnlyA = 0;
        size_t negativeOnlyB = 0;
        // Faces whose discrete winding number (index_twoform / (2*pi)) was non-integral or non-finite.
        size_t nonIntegralWindingA = 0;
        size_t nonIntegralWindingB = 0;
        double maxWindingResidual = 0.0;
    };

    // What the last initialization learned about the pair, for the caller's quality report.
    struct InitDiagnostics
    {
        size_t autoAnchorCount = 0;
        bool available = false; // an initializer has run since construction

        // Rigid pose search (runs in AUTO without landmarks and in PROCRUSTES mode).
        bool poseSearchRan = false;
        double bestProperPoseCost = 0.0;   // best cost over rotations
        double bestImproperPoseCost = 0.0; // best cost over reflections (never used as the pose)
        bool poseAmbiguous = false;        // several rotations fit equally well: the shape looks symmetric
        int nearTiedProperPoses = 1;
        // A reflection fits better than every rotation, but not by enough to be sure the pair is mirrored
        // (near-symmetric shapes such as a pelvis). Measured: a mirrored pelvis gives a cost ratio of 0.87 and
        // a mirrored hand 0.95, against 1.15 and 1.06 for the same pairs unmirrored.
        bool reflectionFitsBetter = false;

        // Homology map (genus >= 1).
        bool phiRepaired = false;             // needed repair and has no independent (raw) confirmation
        int phiRepairedCols = 0;              // number of columns repaired (both directions)
        bool phiRawReverseChecked = false;    // raw (pre-repair) reverse consistency was evaluated
        bool phiRawReverseConsistent = true;  // Phi_BA_raw * Phi_AB_raw == I before repair
        bool explicitPhiDisagrees = false;    // a supplied Phi was kept although the initial map implies another
    };

    class MinimalMatchingSolver
    {
    public:
        MinimalMatchingSolver(ManifoldSurfaceMesh& mesh_A,
                              ManifoldSurfaceMesh& mesh_B,
                              IntrinsicGeometryInterface& geometry_A,
                              IntrinsicGeometryInterface& geometry_B,
                              VertexPositionGeometry& extrinsic_geometry_A,
                              VertexPositionGeometry& extrinsic_geometry_B);

        void optimize(int eps_steps);
        void optimize(double epsilon);

        void buildSpinConnections();
        void buildSkyscraperConnections();

        // Genus > 0 Poincare bundle configuration
        void setHomologyMap(const Eigen::MatrixXi& Phi);
        void rebuildPoincareBundle();
        Eigen::MatrixXi inferAndSetHomologyMap(const VertexData<Vertex>& vertexMapAtoB);
        PhiInferenceResult inferAndSetHomologyMapConsensus(const VertexData<Vertex>& vertexMapAtoB,
                                                           const VertexData<Vertex>& vertexMapBtoA,
                                                           bool requireReverseConsistent = false);
        Eigen::MatrixXi inferAndSetHomologyMapFromPositions(VertexData<Vector3>& pos_A,
                                                            VertexData<Vector3>& pos_B);
        bool hasExplicitHomologyMap() const { return homologyMapExplicitlySet; }

        void closestPointInitialization(VertexData<Vector3> &pos_A,
                                        VertexData<Vector3> &pos_B,
                                        bool allowAutoInferPhi = true);
        void spectralInitialization(bool allowAutoInferPhi = true,
                                    PhiInferenceResult* outPhiResult = nullptr);
        SpectralInitResult spectralInitialization(const SpectralInitOptions& initOpts,
                                                  bool allowAutoInferPhi = true,
                                                  PhiInferenceResult* outPhiResult = nullptr);
        ProcrustesInitResult procrustesInitialization(VertexData<Vector3>& pos_A,
                                                      VertexData<Vector3>& pos_B,
                                                      bool allowAutoInferPhi = true,
                                                      PhiInferenceResult* outPhiResult = nullptr);
        InitMode autoInitialization(VertexData<Vector3>& pos_A,
                                    VertexData<Vector3>& pos_B,
                                    bool allowAutoInferPhi = true,
                                    PhiInferenceResult* outPhiResult = nullptr,
                                    std::vector<Landmark>* outAutoAnchors = nullptr);
        InitMode autoInitialization(VertexData<Vector3>& pos_A,
                                    VertexData<Vector3>& pos_B,
                                    const SpectralInitOptions& specOpts,
                                    bool allowAutoInferPhi = true,
                                    PhiInferenceResult* outPhiResult = nullptr,
                                    std::vector<Landmark>* outAutoAnchors = nullptr);
        void initializeFromTargetFaces(const VertexData<Face>& targetFaceAtoB,
                                       const VertexData<Face>& targetFaceBtoA);
        void setLandmarks(const std::vector<Landmark> &landmarks);

        // Resolution-aware epsilon helpers calibrated to mesh edge length h and EPSILON0
        double recommendedEpsilon(double targetCoreRadiusInEdges = 0.75) const;
        std::vector<double> recommendedEpsilonSchedule() const;

        // Verification helper: applies the g >= 1 matrix-free BLOPEX initialization operator to x
        geometrycentral::Vector<std::complex<double>> applyMatrixFreeInitMatvec(
            const VertexData<Face>& targetFaceAtoB,
            const VertexData<Face>& targetFaceBtoA,
            const geometrycentral::Vector<std::complex<double>>& x,
            Vector<double>* outFlatHolA = nullptr,
            Vector<double>* outFlatHolB = nullptr) const;

        std::pair<VertexData<SurfacePoint>, VertexData<SurfacePoint>> extractCorrespondence(ExtractionStats* stats = nullptr);
        std::pair<EdgeData<std::vector<SurfacePoint>>, EdgeData<std::vector<SurfacePoint>>> extractEdgeCorrespondence();

        // Diagnostics & genus > 0 accessors
        int genus() const { return surfaceGenus; }
        const CohomologyBasis& cohomologyA() const { return cohom_A; }
        const CohomologyBasis& cohomologyB() const { return cohom_B; }
        const PoincareBundleConnection& poincare() const { return poincareBundle; }
        const Vector<double>& getFlatHolonomyA() const { return flatHolonomyA; }
        const Vector<double>& getFlatHolonomyB() const { return flatHolonomyB; }
        void setFlatHolonomy(const Vector<double>& cA, const Vector<double>& cB);

        double evaluateDirichletEnergy() const;
        double evaluateDoubleWellEnergy() const;
        double evaluateGinzburgLandauEnergy(double epsilon) const;

        MinimalMatchingOptions options;
        InitDiagnostics lastInitDiagnostics; // filled by every initializer
        // Throws unless a section of the right size exists (and, for genus >= 1, the bundle is built).
        void requireSectionOrThrow(const char* what) const;
        double EPSILON = 0.001;
        double EPSILON0 = 1;

        double lastFinalEnergy = 0.0;
        int lastLbfgsRet = 0;
        int lastLbfgsIters = 0;
        int lastCostFnCalls = 0;
        double lastCostFnMs = 0.0;
        double lastDirichletMs = 0.0;
        double lastInitBuildMs = 0.0;
        double lastInitWarmStartMs = 0.0;
        double lastInitBlopexMs = 0.0;
        double lastInitMatvecMs = 0.0;
        int lastInitMatvecCalls = 0;

        // Vectorized representation
        geometrycentral::Vector<std::complex<double>> initializationSection, currentSection;
        // Matrix representation
        DenseMatrix<std::complex<double>> initializationSectionMatrix, currentSectionMatrix;

        size_t vertexIndex(Vertex v_A, Vertex v_B)
        {
            return productMesh.vertexIndex(v_A, v_B);
        }

    protected:
        // Base two-dimensional geometries
        ManifoldSurfaceMesh &mesh_A, &mesh_B;
        IntrinsicGeometryInterface &geometry_A, &geometry_B;
        VertexPositionGeometry &extrinsic_geometry_A, &extrinsic_geometry_B;

        // 4D cell complex representing A x B
        ProductMesh productMesh;

        // Represent connections on the product mesh by connections on each slice of A and B separately
        // The closest point connection describes the connection whose singularities try to lie at the points specified by the vertex -> face map
        VertexData<HalfedgeData<Vector2>> closestPointConnection_A;
        VertexData<HalfedgeData<Vector2>> closestPointConnection_B;
        VertexData<FaceData<double>> closestPointCurvature_A;
        VertexData<FaceData<double>> closestPointCurvature_B;

        HalfedgeData<Vector2> correspondenceConnection_A;
        HalfedgeData<Vector2> correspondenceConnection_B;
        FaceData<double> correspondenceCurvature_A;
        FaceData<double> correspondenceCurvature_B;

        VertexData<HalfedgeData<Vector2>> correspondenceConnection_AxB_A;
        VertexData<HalfedgeData<Vector2>> correspondenceConnection_AxB_B;
        Vector<double> correspondenceCurvature_AxB;


        SparseMatrix<std::complex<double>> connectionLaplacian_A, connectionLaplacian_B;
        SparseMatrix<std::complex<double>> massMatrix_A, massMatrix_B;
        SparseMatrix<double> massMatrixReal_A, massMatrixReal_B;

        SparseMatrix<std::complex<double>> connectionLaplacian_AxB;
        SparseMatrix<std::complex<double>> massMatrix_AxB;

        PinnedCoexactSolver coexactSolver_A, coexactSolver_B;

        // Genus > 0 cohomology bases, Poincare bundle, and flat-connection parameters (c^A, c^B)
        int surfaceGenus = 0;
        bool homologyMapExplicitlySet = false;
        double cachedMeanEdgeLength = 1.0;
        double cachedAreaA = 1.0;
        double cachedAreaB = 1.0;
        CohomologyBasis cohom_A, cohom_B;
        PoincareBundleConnection poincareBundle;
        Vector<double> flatHolonomyA, flatHolonomyB;
        double flatHolonomyScale = 1.0;

        // Reusable L-BFGS workspaces (eliminates per-iteration heap allocations for g >= 1)
        DenseMatrix<std::complex<double>> workZ, workGradZ;

        void buildPoincareBundleInternal(const Eigen::MatrixXi& Phi);

        HalfedgeData<Vector2> leviCivita_A, leviCivita_B;
        HalfedgeData<Vector2> spinConnection_A, spinConnection_B;
        HalfedgeData<Vector2> skyscraperConnection_A, skyscraperConnection_B;
        FaceData<double> gaussCurvature_A, gaussCurvature_B;
        FaceData<double> spinCurvature_A, spinCurvature_B;
        FaceData<double> areaCurvature_A, areaCurvature_B;

        void buildProductConnectionLaplacian();

        // Ginzburg-Landau optimization
        double dirichletEnergy(geometrycentral::Vector<std::complex<double>> &psi);
        double doubleWellPotential(geometrycentral::Vector<std::complex<double>> &psi);
        double ginzburgLandauEnergy(double epsilon, geometrycentral::Vector<std::complex<double>> &psi);

        geometrycentral::Vector<std::complex<double>> dirichletEnergyGradient(geometrycentral::Vector<std::complex<double>> &psi);
        geometrycentral::Vector<std::complex<double>> doubleWellPotentialGradient(geometrycentral::Vector<std::complex<double>> &psi);
        geometrycentral::Vector<std::complex<double>> ginzburgLandauGradient(double epsilon, geometrycentral::Vector<std::complex<double>> &psi);

        double dirichletEnergy(DenseMatrix<std::complex<double>> &psi);
        double doubleWellPotential(DenseMatrix<std::complex<double>> &psi);
        double ginzburgLandauEnergy(double epsilon, DenseMatrix<std::complex<double>> &psi);

        DenseMatrix<std::complex<double>> dirichletEnergyGradient(DenseMatrix<std::complex<double>> &psi);
        DenseMatrix<std::complex<double>> doubleWellPotentialGradient(DenseMatrix<std::complex<double>> &psi);
        DenseMatrix<std::complex<double>> ginzburgLandauGradient(double epsilon, DenseMatrix<std::complex<double>> &psi);


        static double costFunction(void *instance,
                           const geometrycentral::Vector<double> &x,
                           geometrycentral::Vector<double> &g);
        static double costFunctionRaw(void *instance,
                           const double *x,
                           double *g,
                           int n);

        // Landmarks via Singularity Pinning
        std::vector<Landmark> landmarks;
        DenseMatrix<double> singularityPinningPotential;

        void computeSingularityPinningPotential();
    };

    inline Vector3 point2triangle_projection(Vector3 p, Vector3 a, Vector3 b, Vector3 c)
    {
        const Vector3 ab = b - a;
        const Vector3 ac = c - a;
        const Vector3 ap = p - a;

        const float d1 = dot(ab, ap);
        const float d2 = dot(ac, ap);
        if (d1 <= 0.f && d2 <= 0.f) return a; //#1

        const Vector3 bp = p - b;
        const float d3 = dot(ab, bp);
        const float d4 = dot(ac, bp);
        if (d3 >= 0.f && d4 <= d3) return b; //#2

        const Vector3 cp = p - c;
        const float d5 = dot(ab, cp);
        const float d6 = dot(ac, cp);
        if (d6 >= 0.f && d5 <= d6) return c; //#3

        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f)
        {
            const float v = d1 / (d1 - d3);
            return a + v * ab; //#4
        }

        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f)
        {
            const float v = d2 / (d2 - d6);
            return a + v * ac; //#5
        }

        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f)
        {
            const float v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return b + v * (c - b); //#6
        }

        const float denom = 1.f / (va + vb + vc);
        const float v = vb * denom;
        const float w = vc * denom;
        return a + v * ab + w * ac; //#0
    }

    inline double point2triangle_distance(Vector3 p, Vector3 a, Vector3 b, Vector3 c)
    {
        return (p - point2triangle_projection(p, a,b,c)).norm();
    }

    // Pretty slow...
    inline std::tuple<Face,Vector3>
                closestPoint(Vector3 query_point,
                     ManifoldSurfaceMesh &target_mesh,
                     const VertexData<Vector3> &target_pos)
    {
        double min_dist = std::numeric_limits<double>::max();
        Face closest_face = target_mesh.face(0);
        Vector3 closest_point{0,0,0};

        for (Face f : target_mesh.faces())
        {
            Halfedge ij = f.halfedge(), jk = ij.next(), ki = jk.next();
            Vertex i = ij.vertex(), j = jk.vertex(), k = ki.vertex();

            Vector3 proj = point2triangle_projection(query_point, target_pos[i], target_pos[j], target_pos[k]);
            double dist = (proj - query_point).norm();

            if (dist < min_dist)
            {
                min_dist = dist;
                closest_face = f;
                closest_point = proj;
            }
        }

        return std::make_tuple(closest_face, closest_point);
    }

    inline Vector3 computeBarycentricCoords(const Vector3& A, const Vector3& B,
                                            const Vector3& C, const Vector3& P) {
        // Vectors representing the edges of the main triangle
        Vector3 v0 = B - A;
        Vector3 v1 = C - A;
        Vector3 v2 = P - A;

        // Compute dot products in double precision
        const double dot00 = dot(v0, v0);
        const double dot01 = dot(v0, v1);
        const double dot11 = dot(v1, v1);
        const double dot20 = dot(v2, v0);
        const double dot21 = dot(v2, v1);

        // Compute denominator
        const double denom = dot00 * dot11 - dot01 * dot01;

        // Check if the triangle is degenerate (denominator is zero or close to zero)
        if (std::abs(denom) < 1e-12) {
            return Vector3(-1.0, -1.0, -1.0);
        }

        // Compute barycentric coordinates (u, v, w)
        const double beta_u = (dot11 * dot20 - dot01 * dot21) / denom;
        const double gamma_v = (dot00 * dot21 - dot01 * dot20) / denom;
        const double alpha_w = 1.0 - beta_u - gamma_v;

        return Vector3(alpha_w, beta_u, gamma_v);
    }

    inline SurfacePoint closestSurfacePoint(Vector3 query_point, ManifoldSurfaceMesh &target_mesh, VertexData<Vector3> &embedding)
    {
        auto [f, b] = closestPoint(query_point, target_mesh, embedding);

        std::vector<Vertex> vc_A = {f.halfedge().vertex(), f.halfedge().next().vertex(), f.halfedge().next().next().vertex()};
        Vector3 bc = computeBarycentricCoords(embedding[vc_A[0]], embedding[vc_A[1]], embedding[vc_A[2]],
            b
        );

        return {f,bc};
    }

}
