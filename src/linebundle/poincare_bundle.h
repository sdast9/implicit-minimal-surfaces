#pragma once

#include "linebundle/coexact_solver.h"
#include "linebundle/cohomology.h"

#include "geometrycentral/numerical/linear_algebra_types.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/utilities/vector2.h"

#include <Eigen/Dense>
#include <complex>
#include <vector>

namespace minimalmatching
{
    struct IndexedEdge
    {
        size_t iTail;
        size_t iTip;
        double weight;
    };

    enum class BaseCurvatureMode
    {
        AREA = 0,
        ARAKELOV // 2*pi*g * omega_Bergman + 0.5 * K (cancels BBH finite-eps conformal-factor drift)
    };

    struct CurvatureGuardStats
    {
        bool triggered = false;
        int diffusionSteps = 0;
        double blendFactor = 1.0;
        double rawMaxAbs = 0.0;
        double finalMaxAbs = 0.0;
        double totalSum = 0.0;
    };

    // Validates that total face curvature is finite and within `tol` of 2*pi (Gauss-Bonnet / degree-1 check).
    // Throws std::runtime_error if violated rather than silently spreading large curvature errors across faces.
    void validateTotalCurvature2Pi(const geometrycentral::Vector<double>& F,
                                   const char* label,
                                   double tol = 1e-4);

    // Exact non-separable Poincare complex line bundle L_Phi -> A x B for closed genus g >= 1 surfaces.
    // Carries first Chern class:
    //   c_1(L_Phi) = pi_A^* omega_A + pi_B^* omega_B + sum_{j,k} M_{jk} (pi_A^*[n_j] \smile pi_B^*[n'_k]),
    // where M = -Phi^T J_B and Phi^T J_B Phi = J_A.
    class PoincareBundleConnection
    {
    public:
        PoincareBundleConnection() = default;

        void build(geometrycentral::surface::ManifoldSurfaceMesh& meshA,
                   geometrycentral::surface::IntrinsicGeometryInterface& geomA,
                   const CohomologyBasis& cohomA,
                   const PinnedCoexactSolver& coexactA,
                   geometrycentral::surface::ManifoldSurfaceMesh& meshB,
                   geometrycentral::surface::IntrinsicGeometryInterface& geomB,
                   const CohomologyBasis& cohomB,
                   const PinnedCoexactSolver& coexactB,
                   const Eigen::MatrixXi& Phi,
                   double minLaplacianWeight = 1e-2,
                   BaseCurvatureMode curvatureMode = BaseCurvatureMode::ARAKELOV,
                   int arakelovSmoothingSteps = 0,
                   double maxSafeFaceCurvature = 0.25 * M_PI,
                   bool verbose = true);

        bool isBuilt() const { return built; }
        int genus() const { return g; }
        int numFlatParams() const { return 4 * g; }

        // Edge phase angles along canonical edge orientation e.halfedge()
        double edgeAngleA(size_t iEdgeA, size_t iVertB, const geometrycentral::Vector<double>& cA_val) const;
        double edgeAngleB(size_t iVertA, size_t iEdgeB, const geometrycentral::Vector<double>& cB_val) const;

        // Halfedge phase angles (oriented along he) and complex parallel transport e^{i Phi}
        double halfedgeAngleA(geometrycentral::surface::Halfedge heA,
                              size_t iVertB,
                              const geometrycentral::surface::EdgeData<size_t>& eIndA,
                              const geometrycentral::Vector<double>& cA_val) const;
        double halfedgeAngleB(size_t iVertA,
                              geometrycentral::surface::Halfedge heB,
                              const geometrycentral::surface::EdgeData<size_t>& eIndB,
                              const geometrycentral::Vector<double>& cB_val) const;

        geometrycentral::Vector2 transportA(geometrycentral::surface::Halfedge heA,
                                            size_t iVertB,
                                            const geometrycentral::surface::EdgeData<size_t>& eIndA,
                                            const geometrycentral::Vector<double>& cA_val) const;
        geometrycentral::Vector2 transportB(size_t iVertA,
                                            geometrycentral::surface::Halfedge heB,
                                            const geometrycentral::surface::EdgeData<size_t>& eIndB,
                                            const geometrycentral::Vector<double>& cB_val) const;

        // Exact mixed 2-cell curvature F(e_A x e_B) = 2*pi * sum_{j,k} M_{jk} eta_j(e_A) eta'_k(e_B)
        double mixedQuadCurvature(size_t iEdgeA, size_t iEdgeB) const;

        // Base area curvatures (each summing to 2*pi)
        const geometrycentral::Vector<double>& baseCurvatureA() const { return areaCurvatureA; }
        const geometrycentral::Vector<double>& baseCurvatureB() const { return areaCurvatureB; }

        // Lumped DEC vertex masses
        const geometrycentral::Vector<double>& lumpedMassA() const { return massA; }
        const geometrycentral::Vector<double>& lumpedMassB() const { return massB; }

        // Fused O(|E_A||V_B| + |V_A||E_B|) lumped-mass slicewise DEC Dirichlet energy and analytical gradients
        double dirichletEnergyAndGradientRaw(
            const std::complex<double>* zData,
            const geometrycentral::Vector<double>& cA_val,
            const geometrycentral::Vector<double>& cB_val,
            std::complex<double>* gradZData,
            geometrycentral::Vector<double>& gradCA,
            geometrycentral::Vector<double>& gradCB,
            int numThreads = 0) const;

        double dirichletEnergyAndGradient(
            const geometrycentral::DenseMatrix<std::complex<double>>& Z,
            const geometrycentral::Vector<double>& cA_val,
            const geometrycentral::Vector<double>& cB_val,
            geometrycentral::DenseMatrix<std::complex<double>>& gradZ,
            geometrycentral::Vector<double>& gradCA,
            geometrycentral::Vector<double>& gradCB,
            int numThreads = 0) const;

        double dirichletEnergy(
            const geometrycentral::DenseMatrix<std::complex<double>>& Z,
            const geometrycentral::Vector<double>& cA_val,
            const geometrycentral::Vector<double>& cB_val,
            int numThreads = 0) const;

        // Gauge-transformed Dirichlet energy (applies random 4D vertex gauge chi(v, w) to connection & Z)
        double dirichletEnergyGaugeTransformed(
            const geometrycentral::DenseMatrix<std::complex<double>>& Z,
            const geometrycentral::Vector<double>& cA_val,
            const geometrycentral::Vector<double>& cB_val,
            const geometrycentral::DenseMatrix<double>& chi) const;

        // Build single-slice DEC connection Laplacian (used e.g. to estimate EPSILON0)
        geometrycentral::SparseMatrix<std::complex<double>> buildSliceLaplacianA(
            size_t iVertB, const geometrycentral::Vector<double>& cA_val) const;
        geometrycentral::SparseMatrix<std::complex<double>> buildSliceLaplacianB(
            size_t iVertA, const geometrycentral::Vector<double>& cB_val) const;

        const Eigen::MatrixXi& homologyMap() const { return PhiMat; }
        const Eigen::MatrixXi& couplingMatrix() const { return MMat; }
        const geometrycentral::DenseMatrix<double>& harmonicFormsA() const { return etaA; }
        const geometrycentral::DenseMatrix<double>& harmonicFormsB() const { return etaB; }
        const geometrycentral::DenseMatrix<double>& vertexPotentialsA() const { return thetaA; }
        const geometrycentral::DenseMatrix<double>& vertexPotentialsB() const { return thetaB; }
        const geometrycentral::DenseMatrix<double>& vertexPotentialsATransposed() const { return thetaA_T; }
        const geometrycentral::DenseMatrix<double>& vertexPotentialsBTransposed() const { return thetaB_T; }
        const geometrycentral::DenseMatrix<double>& crossCoefficientsA() const { return crossCoeffA; }
        const geometrycentral::DenseMatrix<double>& crossCoefficientsB() const { return crossCoeffB; }
        const geometrycentral::DenseMatrix<double>& crossCoefficientsATransposed() const { return crossCoeffA_T; }
        const geometrycentral::DenseMatrix<double>& crossCoefficientsBTransposed() const { return crossCoeffB_T; }
        const geometrycentral::Vector<double>& baseEdgeAnglesA() const { return phiBaseA; }
        const geometrycentral::Vector<double>& baseEdgeAnglesB() const { return phiBaseB; }
        const std::vector<IndexedEdge>& edgeListA() const { return edgesA; }
        const std::vector<IndexedEdge>& edgeListB() const { return edgesB; }
        BaseCurvatureMode baseCurvatureMode() const { return activeCurvatureMode; }
        const CurvatureGuardStats& curvatureGuardStatsA() const { return curvStatsA; }
        const CurvatureGuardStats& curvatureGuardStatsB() const { return curvStatsB; }

    private:
        bool built = false;
        int g = 0;
        int twoG = 0;
        size_t nVA = 0, nEA = 0, nFA = 0;
        size_t nVB = 0, nEB = 0, nFB = 0;
        BaseCurvatureMode activeCurvatureMode = BaseCurvatureMode::ARAKELOV;
        CurvatureGuardStats curvStatsA, curvStatsB;

        Eigen::MatrixXi PhiMat;
        Eigen::MatrixXi MMat;
        Eigen::MatrixXd MMatDouble;

        geometrycentral::Vector<double> areaCurvatureA, areaCurvatureB;
        geometrycentral::Vector<double> phiBaseA, phiBaseB;

        // O(g(|E| + |V|)) precomputed arrays + transposed layouts for contiguous Eigen GEMM/GEMV
        geometrycentral::DenseMatrix<double> etaA, thetaA, thetaA_T;
        geometrycentral::DenseMatrix<double> etaB, thetaB, thetaB_T;
        geometrycentral::DenseMatrix<double> crossCoeffA, crossCoeffA_T; // (nEA x 2g) and (2g x nEA)
        geometrycentral::DenseMatrix<double> crossCoeffB, crossCoeffB_T; // (nEB x 2g) and (2g x nEB)

        std::vector<IndexedEdge> edgesA, edgesB;
        geometrycentral::Vector<double> massA, massB;
    };
} // namespace minimalmatching
