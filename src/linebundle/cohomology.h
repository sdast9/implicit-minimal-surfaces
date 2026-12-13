#pragma once

#include "geometrycentral/numerical/linear_algebra_types.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"

#include <Eigen/Dense>
#include <string>
#include <utility>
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

        // Evidence recorded BEFORE any repair, cross-direction candidate injection or fallback.
        // The fields above describe the RETURNED matrices: after a repair, reverseConsistent can hold
        // by construction (the repaired direction is pulled onto the inverse of the other one), so it
        // is independent evidence only when rawReverseConsistent is also true.
        // (For genus 0, inferHomologyMapConsensus() sets the three raw* flags true and antiSymplecticAtoB false.)
        bool rawSymplecticAtoB = false;    // top-vote A->B matrix is symplectic on its own
        bool rawSymplecticBtoA = false;    // top-vote B->A matrix is symplectic on its own
        bool rawReverseConsistent = false; // raw top-vote matrices are mutually inverse (independent evidence)
        bool antiSymplecticAtoB = false;   // raw A->B satisfies Phi^T J_B Phi == -J_A (orientation-reversing map)
    };

    struct PhiCandidateScore
    {
        Eigen::MatrixXi Phi;
        double hodgeDistortion = 0.0; // >= 1.0 (1.0 = exact conformal isometry on H^1)
        std::string source;           // e.g. "twistA[0]+1", "twistB[1]-1", "extra[0]"
    };

    struct PhiNearbyScreenResult
    {
        bool checked = false;
        double activeHodgeDistortion = 0.0;
        double bestNearbyHodgeDistortion = 0.0;
        Eigen::MatrixXi bestNearbyPhi;
        std::string bestNearbySource;
        int candidatesEvaluated = 0;
        std::vector<PhiCandidateScore> topCandidates; // sorted ascending by hodgeDistortion (excluding active)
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

        // (tail, tip) vertex indices of each oriented generator edge e_k.halfedge(), in generator order.
        // Filled by build(); plain indices, so it stays valid after the mesh is gone (used by basisFingerprint()).
        std::vector<std::pair<size_t, size_t>> generatorEdgeEndpoints;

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

        // Verify Phi^T * J_B * Phi == -J_A (exact integer arithmetic): the homology action of an
        // orientation-REVERSING map. Same shape rules as isSymplectic(); for genus 0 (empty matrices)
        // both predicates are vacuously true.
        static bool isAntiSymplectic(const Eigen::MatrixXi& Phi,
                                     const Eigen::MatrixXi& J_A,
                                     const Eigen::MatrixXi& J_B);

        // Identity of this basis as 16 lowercase hex characters: 64-bit FNV-1a over nV, nE, nF, genus and,
        // for each generator in order, the tail and tip vertex indices of its oriented generator edge
        // (every value hashed as 8 little-endian bytes). Deterministic for a fixed mesh; changes when
        // generator order, orientation or vertex numbering changes. A Phi matrix is only meaningful
        // together with the two bases it was expressed in: isSymplectic() is necessary, not sufficient.
        std::string basisFingerprint() const;

        // Exact unimodular integer matrix inversion for skew-symmetric/unimodular C (|det(C)| == 1).
        static Eigen::MatrixXi invertUnimodularIntegerMatrix(const Eigen::MatrixXi& C);

        // L2 Hodge Gram matrix G_{jk} = <eta_j, eta_k>_{star1} of the discrete harmonic 1-forms (2g x 2g SPD).
        Eigen::MatrixXd harmonicGramMatrix() const;

        // Elementary symplectic transvection (Dehn twist around basis curve k): T = I + power * e_k (J e_k)^T.
        // Satisfies T^T * J * T == J identically for any skew-symmetric J.
        static Eigen::MatrixXi elementaryDehnTwist(const Eigen::MatrixXi& J, int generatorIdx, int power = 1);

        // Symmetrized conformal/Hodge distortion of a symplectic homology map Phi on H^1:
        //   D_Hodge(Phi) = (1 / 4g) * [tr(G_B^{-1} Phi G_A Phi^T) + tr(G_A^{-1} Phi^{-1} G_B Phi^{-T})] >= 1.
        // Equals 1 iff Phi is induced by a conformal isomorphism on H^1; spikes under Dehn twists.
        // Returns +inf if Phi is not symplectic or genus == 0.
        static double computeHodgeDistortion(const CohomologyBasis& cohomA,
                                             const CohomologyBasis& cohomB,
                                             const Eigen::MatrixXi& Phi);

        // Screen all elementary Dehn twists (Phi * T_{A,k}^{+/-1} and T_{B,k}^{+/-1} * Phi) plus any
        // caller-supplied extra symplectic candidates by Hodge distortion in O(g^4) time (< 2 ms at g=22).
        static PhiNearbyScreenResult screenNearbySymplecticCandidates(
            const CohomologyBasis& cohomA,
            const CohomologyBasis& cohomB,
            const Eigen::MatrixXi& activePhi,
            const std::vector<Eigen::MatrixXi>& extraCandidates = {},
            int maxTopCandidates = 5);
    };
} // namespace minimalmatching
