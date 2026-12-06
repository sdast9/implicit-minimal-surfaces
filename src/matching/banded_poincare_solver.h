#pragma once

#include "linebundle/coexact_solver.h"
#include "linebundle/cohomology.h"
#include "linebundle/poincare_bundle.h"
#include "matching/minimal_matching.h"
#include "utilities/large_buffer.h"

#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Dense>
#include <complex>
#include <cstdint>
#include <utility>
#include <vector>

namespace minimalmatching
{
    struct BandedSolverOptions
    {
        int bandRings = 6;
        double doubleWellCoeff = 20.0;
        double trivialConnectionBlendingWeight = 1.0;
        bool initializeFlatHolonomyFromMap = true;
        bool removeResidualSliceHolonomyOnInit = true;
        bool useBfsWarmStart = true;
        double blopexTol = 1e-4;
        int blopexMaxIterations = 300;
        int maxIterations = 300;
        int lbfgsMemSize = 4;
        int numThreads = 0;
        bool verbose = false;
    };

    struct BandedSolveStats
    {
        int bandRings = 0;
        size_t nVA = 0;
        size_t nVB = 0;
        size_t nInterior = 0;
        size_t nCollar = 0;
        size_t nTotal = 0;
        size_t nBandedEdgesA = 0;
        size_t nBandedEdgesB = 0;
        size_t collarDegOkA = 0;
        size_t collarDegOkB = 0;
        size_t collarTouchA = 0;
        size_t collarTouchB = 0;

        double buildBandMs = 0.0;
        double coexactStreamMs = 0.0;
        double warmStartMs = 0.0;
        double blopexMs = 0.0;
        int blopexMatvecs = 0;
        double poincarePrepMs = 0.0;
        double stokesCheckMs = 0.0;
        double solveMs = 0.0;
        double extractMs = 0.0;

        double finalEnergy = 0.0;
        int lbfgsRet = 0;
        int lbfgsIters = 0;
        int costFnCalls = 0;
    };

    // O(K |V|) Sparse Banded k-Ring Poincare Bundle Ginzburg-Landau Solver for closed g >= 1 surfaces.
    // Restricts optimization DOFs to a symmetric k-ring neighborhood around an initial correspondence
    // plus a frozen unit-modulus 1-ring Dirichlet collar whose exact discrete Stokes' theorem winding
    // is verified to be +1 on every slice prior to L-BFGS optimization.
    class BandedPoincareSolver
    {
    public:
        BandedPoincareSolver(geometrycentral::surface::ManifoldSurfaceMesh& meshA,
                             geometrycentral::surface::ManifoldSurfaceMesh& meshB,
                             geometrycentral::surface::IntrinsicGeometryInterface& geomA,
                             geometrycentral::surface::IntrinsicGeometryInterface& geomB,
                             geometrycentral::surface::VertexPositionGeometry& extGeomA,
                             geometrycentral::surface::VertexPositionGeometry& extGeomB,
                             const CohomologyBasis& cohomA,
                             const CohomologyBasis& cohomB,
                             const PinnedCoexactSolver& coexactA,
                             const PinnedCoexactSolver& coexactB,
                             const PoincareBundleConnection& poincare);

        // Build symmetric k-ring interior band B_int and 1-ring Dirichlet collar dB,
        // plus slice-grouped banded edge arrays and slice-local triangle index lists.
        void buildBand(const geometrycentral::surface::VertexData<geometrycentral::surface::Face>& targetFaceAtoB,
                       const geometrycentral::surface::VertexData<geometrycentral::surface::Face>& targetFaceBtoA,
                       int bandRings);

        // Precompute singularity pinning potential V(iA, iB) ONLY on the nInt interior band entries
        // from 1D landmark heat-method distances (never allocates V_A x V_B).
        void setLandmarks(const std::vector<Landmark>& landmarks);

        // Streaming low-memory co-exact trivial connection init -> BFS parallel-transport warm start ->
        // banded BLOPEX -> exact Poincare edge transports -> unit-modulus collar freeze ->
        // pre-solve exact Stokes' theorem winding verification on all slices.
        void initializeFromTargetFaces(
            const geometrycentral::surface::VertexData<geometrycentral::surface::Face>& targetFaceAtoB,
            const geometrycentral::surface::VertexData<geometrycentral::surface::Face>& targetFaceBtoA);

        // Banded L-BFGS Ginzburg-Landau optimization over the 2*nInt real interior DOFs
        // holding the Dirichlet collar and converged flat holonomies fixed.
        void optimize(double epsilonCoef);

        // O(K |V|) banded vortex extraction with Pass-2 1-ring neighbor-coherence tie-breaking
        // and collar-touch boundary proximity diagnostics.
        std::pair<geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>,
                  geometrycentral::surface::VertexData<geometrycentral::surface::SurfacePoint>>
        extractCorrespondence(ExtractionStats* outStats = nullptr);

        // Resolution-aware epsilon helpers calibrated to fine mesh edge length h and EPSILON0.
        double recommendedEpsilon(double targetCoreRadiusInEdges = 0.75) const;
        std::vector<double> recommendedEpsilonSchedule() const;

        // Direct banded Ginzburg-Landau energy & analytical gradient evaluation (for FD & 1T-vs-NT tests).
        double evaluateEnergyAndGradient(const geometrycentral::Vector<double>& x,
                                         geometrycentral::Vector<double>& g,
                                         double epsilonCoef,
                                         int numThreadsOverride = -1) const;

        // Accessors
        size_t numInterior() const { return nInt; }
        size_t numCollar() const { return nTotal - nInt; }
        size_t numTotal() const { return nTotal; }
        double epsilon0() const { return EPSILON0; }
        const geometrycentral::Vector<double>& getFlatHolonomyA() const { return flatHolA; }
        const geometrycentral::Vector<double>& getFlatHolonomyB() const { return flatHolB; }
        Eigen::Map<const geometrycentral::Vector<std::complex<double>>> currentSection() const
        {
            return Eigen::Map<const geometrycentral::Vector<std::complex<double>>>(
                psi.data(), static_cast<Eigen::Index>(psi.size()));
        }
        Eigen::Map<geometrycentral::Vector<std::complex<double>>> currentSection()
        {
            return Eigen::Map<geometrycentral::Vector<std::complex<double>>>(
                psi.data(), static_cast<Eigen::Index>(psi.size()));
        }
        geometrycentral::Vector<double> packInteriorReal() const;
        void unpackInteriorReal(const geometrycentral::Vector<double>& x);
        const BandedSolveStats& stats() const { return solveStats; }
        const std::vector<uint32_t, LargeMmapAllocator<uint32_t>>& entryVertexA() const { return entryA; }
        const std::vector<uint32_t, LargeMmapAllocator<uint32_t>>& entryVertexB() const { return entryB; }

        BandedSolverOptions options;

    private:
        struct BandedEdge
        {
            uint32_t idTail;
            uint32_t idTip;
            uint32_t meshEdgeIdx;
        };

        struct FlatFace
        {
            geometrycentral::surface::Face face;
            uint32_t v[3];
            uint32_t e[3];
            int8_t s[3];
            double curv;
        };

        geometrycentral::surface::ManifoldSurfaceMesh &meshA, &meshB;
        geometrycentral::surface::IntrinsicGeometryInterface &geomA, &geomB;
        geometrycentral::surface::VertexPositionGeometry &extGeomA, &extGeomB;
        const CohomologyBasis &cohomA, &cohomB;
        const PinnedCoexactSolver &coexactA, &coexactB;
        const PoincareBundleConnection &poincare;

        size_t nVA = 0, nVB = 0, nEA = 0, nEB = 0, nFA = 0, nFB = 0;
        int g = 0;
        int twoG = 0;
        double cachedMeanEdgeLength = 1.0;
        double EPSILON0 = 1.0;
        double activeEpsilon = 1.0;

        // Active band layout: [0, nInt) = interior, [nInt, nTotal) = 1-ring Dirichlet collar
        size_t nInt = 0;
        size_t nTotal = 0;
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> entryA; // size nTotal
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> entryB; // size nTotal

        // Per-slice CSR of active (interior + collar) entries
        std::vector<uint32_t> sliceRowPtrA; // size nVA + 1
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> sliceColB;    // size nTotal (sorted by iB within each iA)
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> sliceIdA;     // size nTotal -> global id in [0, nTotal)

        std::vector<uint32_t> sliceColPtrB; // size nVB + 1
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> sliceRowA;    // size nTotal (sorted by iA within each iB)
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> sliceIdB;     // size nTotal -> global id in [0, nTotal)

        // Banded edges grouped by slice (disjoint write targets in Pass 1 & Pass 2 -> lock-free & deterministic)
        std::vector<uint32_t> edgePtrA; // size nVB + 1 (grouped by iB)
        std::vector<BandedEdge, LargeMmapAllocator<BandedEdge>> bandedEdgesA;
        // Unit-modulus edge transports stored as complex<float> (halves RAM & bandwidth; cast to double in inner loops)
        std::vector<std::complex<float>, LargeMmapAllocator<std::complex<float>>> rEdgeA;

        std::vector<uint32_t> edgePtrB; // size nVA + 1 (grouped by iA)
        std::vector<BandedEdge, LargeMmapAllocator<BandedEdge>> bandedEdgesB;
        std::vector<std::complex<float>, LargeMmapAllocator<std::complex<float>>> rEdgeB;

        // Slice-local triangle lists (indices into flatFacesA / flatFacesB)
        std::vector<FlatFace> flatFacesA, flatFacesB;
        std::vector<uint32_t> facePtrA; // size nVB + 1
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> bandedFacesA;
        std::vector<uint32_t> facePtrB; // size nVA + 1
        std::vector<uint32_t, LargeMmapAllocator<uint32_t>> bandedFacesB;

        // Banded section & interior-only pinning potential
        LargeBuffer<std::complex<double>> psi; // size nTotal (mmap-backed for instant OS release)
        std::vector<std::complex<double>, LargeMmapAllocator<std::complex<double>>> collarPsi; // size nTotal - nInt (frozen unit-modulus collar)
        std::vector<double, LargeMmapAllocator<double>> pinningV; // empty if no landmarks, else size nInt
        bool hasLandmarks = false;

        geometrycentral::Vector<double> flatHolA, flatHolB;

        BandedSolveStats solveStats;

        void computeEpsilon0();
        void verifyStokesWinding();
        double evaluateDirichletAndDW(const std::complex<double>* xInterior,
                                      std::complex<double>* gInterior,
                                      double eps,
                                      int numThreads) const;
        static double lbfgsCostFunctionRaw(void* instance,
                                           const double* x,
                                           double* g,
                                           int n);
    };
} // namespace minimalmatching
