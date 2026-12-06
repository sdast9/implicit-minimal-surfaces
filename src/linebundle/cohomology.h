#pragma once

#include "geometrycentral/numerical/linear_algebra_types.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"

#include <Eigen/Dense>
#include <vector>

namespace minimalmatching
{
    struct PhiInferenceResult
    {
        Eigen::MatrixXi PhiAtoB;
        Eigen::MatrixXi PhiBtoA;
        bool symplecticAtoB = false;
        bool symplecticBtoA = false;
        bool reverseConsistent = false; // PhiBtoA * PhiAtoB == I_{2g}
        int unanimousColsAtoB = 0;
        int unanimousColsBtoA = 0;
        int repairedColsAtoB = 0;
        int repairedColsBtoA = 0;
    };

    struct CohomologyBasis
    {
        int genus = 0;
        size_t nV = 0;
        size_t nE = 0;
        size_t nF = 0;
        size_t rootVertexIndex = 0;

        // 2g generator edges from Erickson-Whittlesey shortest-loop tree-cotree decomposition
        std::vector<geometrycentral::surface::Edge> generatorEdges;

        // 2g oriented simple closed primal homology basis loops c_0, ..., c_{2g-1}
        std::vector<std::vector<geometrycentral::surface::Halfedge>> loops;

        // Geodesic edge-lengths of each simple reduced loop c_k
        std::vector<double> loopLengths;

        // (nE x 2g) integer 1-chains representing loops c_k along canonical edge orientations
        Eigen::MatrixXi loopChains;

        // (nE x 2g) dual integer 1-cocycles n_k: d1 * n_k = 0, <n_j, c_k> = delta_{jk}
        Eigen::MatrixXi integerCocycles;

        // (2g x 2g) exact integer cup-product matrix C_{jk} = int_M n_j \smile n_k
        Eigen::MatrixXi cupMatrix;

        // (2g x 2g) skew-symmetric integer intersection matrix J_{jk} = c_j \cdot c_k = (-C^{-1})_{jk}
        Eigen::MatrixXi J;

        // (nE x 2g) discrete harmonic 1-forms eta_k = n_k + d0 * theta_k
        geometrycentral::DenseMatrix<double> harmonicForms;

        // (nV x 2g) vertex potentials theta_k with theta_k(0) = 0
        geometrycentral::DenseMatrix<double> vertexPotentials;

        // Edge Hodge-1 weights used in the harmonic 1-form solve
        geometrycentral::Vector<double> star1Weights;

        // Build Erickson-Whittlesey shortest-loop cohomology basis and harmonic 1-forms
        // on a closed connected orientable mesh.
        void build(geometrycentral::surface::ManifoldSurfaceMesh& mesh,
                   geometrycentral::surface::IntrinsicGeometryInterface& geom,
                   double minCotanWeight = 1e-6);

        // Evaluate integer periods <n_k, loop> for an arbitrary closed oriented loop of halfedges.
        Eigen::VectorXi evaluateCocycles(
            const std::vector<geometrycentral::surface::Halfedge>& closedLoop,
            const geometrycentral::surface::EdgeData<size_t>& eInd) const;

        // Infer the induced homology map Phi in Sp(2g, Z) from a (possibly noisy/coarse) vertex map
        // f_0 : V_A -> V_B by pushing forward each basis loop c_j of A via shortest paths on B:
        //   Phi_{kj} = <n'_k, (f_0)_*(c_j)>.
        static Eigen::MatrixXi inferHomologyMapFromVertexMap(
            geometrycentral::surface::ManifoldSurfaceMesh& meshA,
            const CohomologyBasis& cohomA,
            geometrycentral::surface::ManifoldSurfaceMesh& meshB,
            geometrycentral::surface::IntrinsicGeometryInterface& geomB,
            const CohomologyBasis& cohomB,
            const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vertexMapAtoB);

        // Single-direction multi-representative homotopy consensus Phi inference (when only A->B map is given).
        static Eigen::MatrixXi inferHomologyMapConsensusOneWay(
            geometrycentral::surface::ManifoldSurfaceMesh& meshA,
            geometrycentral::surface::IntrinsicGeometryInterface& geomA,
            const CohomologyBasis& cohomA,
            geometrycentral::surface::ManifoldSurfaceMesh& meshB,
            geometrycentral::surface::IntrinsicGeometryInterface& geomB,
            const CohomologyBasis& cohomB,
            const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vertexMapAtoB,
            int maxShiftLayers = 2);

        // Multi-representative homotopy consensus Phi inference with outlier-bridging pushforward,
        // symplectic validation (Phi^T J_B Phi == J_A), and bidirectional reverse consistency
        // check (Phi_{B->A} * Phi_{A->B} == I_{2g}).
        static PhiInferenceResult inferHomologyMapConsensus(
            geometrycentral::surface::ManifoldSurfaceMesh& meshA,
            geometrycentral::surface::IntrinsicGeometryInterface& geomA,
            const CohomologyBasis& cohomA,
            geometrycentral::surface::ManifoldSurfaceMesh& meshB,
            geometrycentral::surface::IntrinsicGeometryInterface& geomB,
            const CohomologyBasis& cohomB,
            const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vertexMapAtoB,
            const geometrycentral::surface::VertexData<geometrycentral::surface::Vertex>& vertexMapBtoA,
            int maxShiftLayers = 2);

        // Verify symplectic compatibility Phi^T * J_B * Phi == J_A (exact integer arithmetic).
        static bool isSymplectic(const Eigen::MatrixXi& Phi,
                                 const Eigen::MatrixXi& J_A,
                                 const Eigen::MatrixXi& J_B);

        // Exact unimodular integer matrix inversion for skew-symmetric/unimodular C (|det(C)| == 1).
        static Eigen::MatrixXi invertUnimodularIntegerMatrix(const Eigen::MatrixXi& C);
    };
} // namespace minimalmatching
