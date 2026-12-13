
#include "matching/banded_poincare_solver.h"
#include "matching/minimal_matching.h"
#include "matching/penalty_modes.h"
#include "tests/synthetic_meshes.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>

namespace minimalmatching
{
    // Standalone test process only. Perturb the caller's random stream, then
    // verify that registration neither depends on it nor advances it.
    inline bool runReproducibilityTests()
    {
        using namespace testing;
        using C = std::complex<double>;
        geometrycentral::SparseMatrix<C> k(2, 2), m(2, 2);
        m.insert(0, 0) = 1;
        m.insert(1, 1) = 4;
        k.insert(0, 0) = 3;
        k.insert(0, 1) = C{0, 2};
        k.insert(1, 0) = C{0, -2};
        k.insert(1, 1) = 12;
        // M^(-1/2) K M^(-1/2) has diagonal 3 and off-diagonals +/- i.
        // Its eigenvalues are 2 and 4. Scaling K alone doubles both.
        geometrycentral::SparseMatrix<C> twiceK = 2.0 * k;
        auto [a, b] = penaltyScaleModes(k, m, twiceK, m);
        auto check = [&](const auto& mat, const auto& x, double lambda) {
            return std::abs(x.dot(m * x) - C{1, 0}) < 1e-12 &&
                   (mat * x - lambda * (m * x)).norm() < 1e-11;
        };
        const bool eigen = check(k, a, 2.0) && check(twiceK, b, 4.0);
        std::cout << "[Repro.1] Generalized eigenpair and mass normalization: "
                  << (eigen ? "PASS" : "FAIL") << std::endl;

        bool same = true, untouched = true;
        std::array<double, 3> reference{};
        for (unsigned seed : {1u, 73u, 193u})
        {
            std::srand(seed);
            const int expected = std::rand();
            std::srand(seed);
            auto ta = makeTorus(16, 12, 2., 1.), tb = makeTorus(16, 12, 2., 1.);
            MinimalMatchingSolver dense(*ta.mesh, *tb.mesh, *ta.geom, *tb.geom, *ta.geom, *tb.geom);
            dense.setHomologyMap(Eigen::MatrixXi::Identity(2, 2));
            PinnedCoexactSolver ca(*ta.mesh, *ta.geom), cb(*tb.mesh, *tb.geom);
            BandedPoincareSolver band(*ta.mesh, *tb.mesh, *ta.geom, *tb.geom, *ta.geom, *tb.geom,
                                      dense.cohomologyA(), dense.cohomologyB(), ca, cb, dense.poincare());
            auto sa = makeIcosphere(1), sb = makeIcosphere(1);
            for (auto v : sa.mesh->vertices()) sa.geom->vertexPositions[v].x *= 1.7;
            sa.geom->refreshQuantities();
            normalizeUnitArea(*sa.mesh, *sa.geom);
            MinimalMatchingSolver spin(*sa.mesh, *sb.mesh, *sa.geom, *sb.geom, *sa.geom, *sb.geom);
            const std::array<double, 3> scales{spin.EPSILON0, dense.EPSILON0, band.epsilon0()};
            if (seed == 1u) reference = scales;
            for (double scale : scales) same = same && std::isfinite(scale) && scale > 0;
            same = same && scales == reference;
            untouched = (std::rand() == expected) && untouched;
        }
        std::cout << "[Repro.2] Identical spin, dense and banded penalty scales: "
                  << (same ? "PASS" : "FAIL") << std::endl;
        std::cout << "[Repro.3] Caller random stream preserved: "
                  << (untouched ? "PASS" : "FAIL") << std::endl;
        return eigen && same && untouched;
    }
}

int main()
{
    return minimalmatching::runReproducibilityTests() ? 0 : 1;
}
